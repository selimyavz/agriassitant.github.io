"""FAZ 5: Streamlit arayüzü için durum ve iş mantığı denetleyicisi (`DashboardController`).

Arayüz (UI) bileşenlerinden bağımsız saf Python katmanıdır:
  * Tarla/ürün/evre/gün yapılandırması ve simülasyon vs. canlı hava durumu seçimi
  * `AgriPipeline` çalıştırma, sensör geçmişi ve manuel sensör müdahalesi
  * Bekleyen HITL onaylarını (`Onayla` / `Reddet` / `Doz Düzenle` + gerekçe) SQLite'a kaydetme
    ve simülatöre uygulama (`resolve_hitl`)
  * Cooldown ve durum hafızası izleme, zaman ilerletme ve sıfırlama
  * RAG bilgi tabanına doğrudan kaynaklı soru-cevap ve Sabit Takvim karşılaştırma simülasyonu.
"""
from __future__ import annotations

import logging
import math
import os
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, Tuple

from agents.llm import get_llm
from data.crops import CROPS, Crop, get_crop
from data.logger import DEFAULT_DB, LogStore
from tools import calculator as calc
from tools.iot_mock import SensorConfig, SoilSensorSimulator
from tools.weather import MockWeatherProvider, WeatherService
from workflow.benchmark import BenchmarkResult, FixedScheduleConfig, run_benchmark
from workflow.cooldown import ActionType, CooldownConfig, CooldownManager, SensorSnapshot
from workflow.hitl import ApprovalRecord, HITLManager, UserDecision
from workflow.pipeline import AUTO, AgriPipeline, FieldConfig, _is_auto
from workflow.report import ActionItem, DailyReport

logger = logging.getLogger(__name__)

WEATHER_SCENARIOS: Dict[str, Tuple[str, Dict[str, float]]] = {
    "ilik_acik": ("Ilık ve Açık", {"base_temp": 24.0, "amp": 7.0, "humidity": 55.0, "wind": 2.5, "rain_mm": 0.0}),
    "sicak_dalga": ("Sıcak Hava Dalgası", {"base_temp": 31.0, "amp": 8.0, "humidity": 32.0, "wind": 3.5, "rain_mm": 0.0}),
    "saganak_yagis": ("Sağanak Yağış", {"base_temp": 19.0, "amp": 4.0, "humidity": 86.0, "wind": 4.5, "rain_mm": 3.0}),
    "serin_bulutlu": ("Serin ve Bulutlu", {"base_temp": 18.0, "amp": 5.0, "humidity": 72.0, "wind": 2.0, "rain_mm": 0.0}),
    "sicak_ruzgarli": ("Sıcak ve Rüzgarlı", {"base_temp": 28.5, "amp": 8.0, "humidity": 38.0, "wind": 7.5, "rain_mm": 0.0}),
}


def build_weather_service(
    mode: Literal["simulation", "live"] = "simulation",
    scenario_key: str = "ilik_acik",
    custom_params: Optional[Dict[str, float]] = None,
) -> WeatherService:
    """Seçilen moda göre canlı (OpenWeather + fallback) veya simüle hava durumu servisi döndürür."""
    if mode == "live":
        return WeatherService()
    if scenario_key == "ozel" and custom_params is not None:
        return WeatherService(
            providers=[
                MockWeatherProvider(
                    base_temp=float(custom_params.get("base_temp", 24.0)),
                    amp=float(custom_params.get("amp", 7.0)),
                    humidity=float(custom_params.get("humidity", 55.0)),
                    wind=float(custom_params.get("wind", 2.5)),
                    rain_mm=float(custom_params.get("rain_mm", 0.0)),
                )
            ]
        )
    if scenario_key not in WEATHER_SCENARIOS:
        raise KeyError(f"Bilinmeyen hava senaryosu: '{scenario_key}'")
    return WeatherService(providers=[MockWeatherProvider(**WEATHER_SCENARIOS[scenario_key][1])])


class RecordingSensorSource:
    """Simülatörden okuma üretir ve son okumaları grafik gösterimi için saklar."""

    def __init__(self, simulator: SoilSensorSimulator, hours: float = 6.0, step_minutes: float = 60.0):
        self.sim = simulator
        self.hours = hours
        self.step_minutes = step_minutes
        self.history: List[Dict[str, Any]] = []

    def get_readings(self) -> List[Dict[str, Any]]:
        if self.hours <= 0:
            if len(self.history) >= 6:
                return list(self.history[-6:])
            if self.history:
                return list(self.history)
            return [self.sim.read()]
        total_min = self.hours * 60.0
        n_steps = max(6, int(math.ceil(total_min / float(self.step_minutes))))
        dt_min = total_min / n_steps
        batch = [self.sim.step(dt_min) for _ in range(n_steps)]
        self.history.extend(batch)
        if len(self.history) > 240:
            self.history = self.history[-240:]
        return batch

    def apply_irrigation(self, net_mm: float) -> None:
        self.sim.irrigate(net_mm)

    def apply_fertilizer(self, n: float, p2o5: float, k2o: float) -> None:
        self.sim.fertilize(n, p2o5, k2o)


def _default_sim_for_crop(
    crop_key: str,
    start: datetime,
    seed: int = 7,
    stage: Optional[str] = None,
) -> SoilSensorSimulator:
    c: Crop = get_crop(crop_key)
    stage_key = stage or "ciceklenme"
    root_d = calc.root_depth(c, stage_key)
    opt_n, opt_p, opt_k = c.npk_optimal_ppm
    # Başlangıçta hafif nem ve besin ihtiyacı oluşacak gerçekçi değerler
    init_m = 25.0 if c.key == "domates" else 18.5
    return SoilSensorSimulator(
        initial_moisture=init_m,
        npk=(round(opt_n * 0.60, 1), round(opt_p * 0.65, 1), round(opt_k * 0.65, 1)),
        ec=1.3 if c.key == "domates" else 1.8,
        ph=6.5 if c.key == "domates" else 7.1,
        start=start,
        config=SensorConfig(root_depth_m=root_d),
        seed=seed,
    )


def _latest_persisted_ts(log_store: LogStore) -> Optional[datetime]:
    candidates: List[datetime] = []
    queries = (
        "SELECT MAX(last_ts) FROM action_state_memory",
        "SELECT MAX(COALESCE(decided_ts, created_ts)) FROM approval_logs",
        "SELECT MAX(ts) FROM decision_logs",
        "SELECT MAX(ts) FROM sensor_logs",
    )
    for q in queries:
        try:
            row = log_store.conn.execute(q).fetchone()
            val = row[0] if row else None
            if val:
                candidates.append(datetime.fromisoformat(str(val)))
        except Exception:
            continue
    return max(candidates) if candidates else None


class DashboardController:
    """Streamlit oturumu boyunca tarla, simülatör, HITL, Cooldown ve SQLite durumunu yönetir."""

    def __init__(
        self,
        db_path: str | Path = DEFAULT_DB,
        vector_store: Any = AUTO,
        llm: Any = None,
        reports_dir: Optional[str | Path] = None,
        start_time: Optional[datetime] = None,
    ):
        self.log_store = LogStore(db_path)
        default_start = datetime(2026, 7, 15, 8, 0)
        if start_time is not None:
            self.current_time = start_time
        else:
            latest_ts = _latest_persisted_ts(self.log_store)
            self.current_time = latest_ts if (latest_ts is not None and latest_ts > default_start) else default_start
        self.config = FieldConfig(crop="domates", days_since_sowing=70, area_da=5.0, irrigation_efficiency=0.90)
        self.cooldown_config = CooldownConfig(irrigation_cooldown_hours=12.0, fertilization_cooldown_hours=72.0)
        self.require_approval = True
        self._custom_llm = None if (_is_auto(llm) or llm is None) else llm
        self._pending_time_sync = False

        self.sim = _default_sim_for_crop(
            self.config.crop,
            self.current_time - timedelta(hours=6),
            stage=self.config.stage_obj.key,
        )
        self.sensor_source = RecordingSensorSource(self.sim, hours=6.0, step_minutes=60.0)
        self.cooldown = CooldownManager(config=self.cooldown_config, log_store=self.log_store)
        self.hitl = HITLManager(log_store=self.log_store, handler=None)

        self.pipeline = AgriPipeline(
            config=self.config,
            sensor_source=self.sensor_source,
            vector_store=vector_store,
            llm=llm,
            log_store=self.log_store,
            reports_dir=reports_dir,
            require_approval=self.require_approval,
            cooldown_manager=self.cooldown,
            hitl_manager=self.hitl,
        )
        self.last_report: Optional[DailyReport] = None
        self.last_benchmark: Optional[BenchmarkResult] = None

    @property
    def llm_enabled(self) -> bool:
        return self.pipeline.llm is not None

    def llm_status(self) -> Dict[str, Any]:
        provider = (os.getenv("LLM_PROVIDER", "auto") or "auto").strip().lower()
        has_google = bool(os.getenv("GOOGLE_API_KEY"))
        has_openai = bool(os.getenv("OPENAI_API_KEY"))
        has_api_key = (
            (has_google and provider in ("auto", "google", "gemini"))
            or (has_openai and provider in ("auto", "openai"))
            or (self._custom_llm is not None)
        )
        model_hint = os.getenv("LLM_MODEL") or (
            "gemini-2.5-flash" if has_google else ("gpt-4o-mini" if has_openai else None)
        )
        return {
            "enabled": self.llm_enabled,
            "configured_provider": provider,
            "has_api_key": has_api_key,
            "has_google_key": has_google,
            "has_openai_key": has_openai,
            "model_hint": model_hint,
            "last_report_used": bool(self.last_report.llm_used) if self.last_report is not None else False,
        }

    def set_llm_enabled(
        self,
        enabled: bool,
        provider: Optional[str] = None,
        model: Optional[str] = None,
    ) -> bool:
        if not enabled:
            self.pipeline.set_llm(None)
            return False
        if provider is None and model is None and self._custom_llm is not None:
            self.pipeline.set_llm(self._custom_llm)
        else:
            self.pipeline.set_llm(get_llm(provider=provider, model=model))
        return self.llm_enabled

    # ---- Yapılandırma ve Sensör Kontrolü ----
    def configure(
        self,
        crop: str,
        stage: Optional[str] = None,
        days_since_sowing: Optional[int] = None,
        area_da: float = 5.0,
        irrigation_efficiency: float = 0.90,
        fertilizer_splits: int = 1,
        latitude: float = 40.19,
        longitude: float = 29.06,
        require_approval: bool = True,
        cooldown_config: Optional[CooldownConfig] = None,
        reset_on_crop_change: bool = True,
    ) -> FieldConfig:
        prev_crop = self.config.crop
        new_cfg = FieldConfig(
            crop=crop,
            stage=stage,
            days_since_sowing=days_since_sowing,
            area_da=area_da,
            latitude=latitude,
            longitude=longitude,
            irrigation_efficiency=irrigation_efficiency,
            fertilizer_splits=fertilizer_splits,
        )
        self.config = new_cfg
        self.require_approval = bool(require_approval)
        if cooldown_config is not None:
            self.cooldown_config = cooldown_config
            self.cooldown.cfg = cooldown_config

        if reset_on_crop_change and new_cfg.crop != prev_crop:
            self.reset_simulator()
        else:
            self.sim.set_root_depth(calc.root_depth(new_cfg.crop_obj, new_cfg.stage_obj.key))

        self.pipeline.config = self.config
        self.pipeline.require_approval = self.require_approval
        return self.config

    def reset_simulator(self, seed: int = 7) -> None:
        self.sim = _default_sim_for_crop(
            self.config.crop,
            self.current_time - timedelta(hours=6),
            seed=seed,
            stage=self.config.stage_obj.key,
        )
        self.sensor_source = RecordingSensorSource(self.sim, hours=6.0, step_minutes=60.0)
        self.pipeline.sensor_source = self.sensor_source
        self._pending_time_sync = False

    def override_sensor(
        self,
        moisture_pct: Optional[float] = None,
        n_ppm: Optional[float] = None,
        p_ppm: Optional[float] = None,
        k_ppm: Optional[float] = None,
        ec_ds_m: Optional[float] = None,
        ph: Optional[float] = None,
    ) -> Dict[str, float]:
        """Simülatörün anlık toprak durumunu manuel günceller (eşik ve stres testleri için)."""
        if moisture_pct is not None:
            self.sim.moisture = max(0.0, min(100.0, float(moisture_pct)))
            self.sim.pending_mm = 0.0
        if n_ppm is not None:
            self.sim.n = max(0.0, float(n_ppm))
        if p_ppm is not None:
            self.sim.p = max(0.0, float(p_ppm))
        if k_ppm is not None:
            self.sim.k = max(0.0, float(k_ppm))
        if ec_ds_m is not None:
            self.sim.ec = max(0.0, float(ec_ds_m))
        if ph is not None:
            self.sim.ph = max(4.0, min(9.0, float(ph)))
        self._pending_time_sync = False
        return self.current_sensor_state()

    def current_sensor_state(self) -> Dict[str, float]:
        return {
            "moisture_pct": round(self.sim.moisture, 2),
            "n_ppm": round(self.sim.n, 2),
            "p_ppm": round(self.sim.p, 2),
            "k_ppm": round(self.sim.k, 2),
            "ec_ds_m": round(self.sim.ec, 3),
            "ph": round(self.sim.ph, 2),
            "pending_irrigation_mm": round(self.sim.pending_mm, 2),
            "total_irrigation_mm": round(self.sim.total_irrigation_mm, 2),
        }

    def advance_time(self, hours: float, simulate_soil: bool = True) -> datetime:
        if hours <= 0:
            raise ValueError("hours > 0 olmalı")
        if simulate_soil:
            n_steps = max(1, int(math.ceil(hours)))
            dt_min = (hours * 60.0) / n_steps
            batch = [self.sim.step(dt_min) for _ in range(n_steps)]
            self.sensor_source.history.extend(batch)
            if len(self.sensor_source.history) > 240:
                self.sensor_source.history = self.sensor_source.history[-240:]
        else:
            self.sim.now = self.sim.now + timedelta(hours=hours)
        self.current_time = self.current_time + timedelta(hours=hours)
        if abs((self.current_time - self.sim.now).total_seconds()) < 1e-3:
            self.sim.now = self.current_time
        self._pending_time_sync = True
        return self.current_time

    # ---- İş Akışı Çalıştırma ----
    def run_analysis(
        self,
        weather_mode: Literal["simulation", "live"] = "simulation",
        weather_scenario: str = "ilik_acik",
        custom_weather: Optional[Dict[str, float]] = None,
        apply_auto_actions: bool = True,
    ) -> DailyReport:
        self.pipeline.weather = build_weather_service(weather_mode, weather_scenario, custom_weather)
        self.pipeline.config = self.config
        self.pipeline.require_approval = self.require_approval

        delta_hours = (self.current_time - self.sim.now).total_seconds() / 3600.0
        if delta_hours > 1e-6:
            self.sensor_source.hours = delta_hours
        elif self._pending_time_sync and len(self.sensor_source.history) >= 6:
            self.sensor_source.hours = 0.0
        else:
            self.current_time = self.sim.now + timedelta(hours=1)
            self.sensor_source.hours = 1.0
        self._pending_time_sync = False

        report = self.pipeline.run(
            report_date=self.current_time.date(),
            apply_actions=apply_auto_actions,
            reference_time=self.current_time,
        )
        if abs((self.current_time - self.sim.now).total_seconds()) < 1e-3:
            self.sim.now = self.current_time
        self.last_report = report
        return report

    # ---- HITL Onay & Cooldown Yönetimi ----
    def resolve_hitl(
        self,
        approval_id: int,
        status: Literal["approved", "rejected", "modified"],
        modified_amount: Optional[float] = None,
        modified_products_kg_da: Optional[Dict[str, float]] = None,
        modified_nutrients_kg_da: Optional[Dict[str, float]] = None,
        reason: str = "",
        apply_actions: bool = True,
    ) -> ApprovalRecord:
        decision = UserDecision(
            status=status,
            modified_amount=modified_amount,
            modified_products_kg_da=modified_products_kg_da,
            modified_nutrients_kg_da=modified_nutrients_kg_da,
            reason=reason,
        )
        rec = self.pipeline.resolve_approval(
            approval_id=approval_id,
            decision=decision,
            decided_ts=self.current_time,
            apply_actions=apply_actions,
        )
        # Uygulanan suyun toprağa kademeli sızmasını görmek için kısa simülasyon adımı (isteğe bağlı değil,
        # bekleyen havuza eklendi; son rapordaki onay listesini de güncel tutalım)
        if self.last_report is not None:
            new_approvals = [rec if a.approval_id == approval_id else a for a in self.last_report.approvals]
            new_actions = [self._sync_action_item(a, rec) for a in self.last_report.actions]
            self.last_report = self.last_report.model_copy(
                update={"approvals": new_approvals, "actions": new_actions}
            )
        return rec

    @staticmethod
    def _sync_action_item(item: ActionItem, rec: ApprovalRecord) -> ActionItem:
        if item.approval_id != rec.approval_id:
            return item
        if rec.status == "approved":
            return item.model_copy(
                update={
                    "title": item.title.replace("ONAY BEKLİYOR", "ONAYLANDI"),
                    "amount": rec.effective_amount,
                    "approval_status": "approved",
                    "reason": (item.reason + (f" [Onay: {rec.user_reason}]" if rec.user_reason else "")).strip(),
                }
            )
        if rec.status == "modified":
            return item.model_copy(
                update={
                    "title": item.title.replace("ONAY BEKLİYOR", "DOZ DÜZENLENDİ"),
                    "amount": rec.effective_amount,
                    "approval_status": "modified",
                    "reason": (
                        f"Önerilen {rec.proposed_amount:g} -> düzenlenen {rec.effective_amount:g} {rec.unit}."
                        + (f" Gerekçe: {rec.user_reason}" if rec.user_reason else "")
                    ),
                }
            )
        if rec.status == "rejected":
            return item.model_copy(
                update={
                    "kind": "bilgi",
                    "title": f"{'Sulama' if rec.action_type == 'sulama' else 'Gübreleme'} (REDDEDİLDİ)",
                    "amount": 0.0,
                    "approval_status": "rejected",
                    "reason": rec.user_reason or "Kullanıcı tarafından reddedildi.",
                }
            )
        return item

    def cooldown_overview(self) -> List[Dict[str, Any]]:
        snap = SensorSnapshot(
            moisture_pct=max(0.0, min(100.0, round(self.sim.moisture, 2))),
            n_ppm=max(0.0, round(self.sim.n, 2)),
            p_ppm=max(0.0, round(self.sim.p, 2)),
            k_ppm=max(0.0, round(self.sim.k, 2)),
            ec_ds_m=max(0.0, round(self.sim.ec, 3)),
            ph=max(0.0, min(14.0, round(self.sim.ph, 2))),
        )
        cards: List[Dict[str, Any]] = []
        for act in ("sulama", "gubreleme"):
            act_t: ActionType = act  # type: ignore[assignment]
            ev = self.cooldown.evaluate(self.config.crop, act_t, snap, now=self.current_time)
            mem = self.cooldown.get_last_state(self.config.crop, act_t)
            cards.append({
                "action_type": act_t,
                "evaluation": ev,
                "memory": mem,
            })
        return cards

    def clear_cooldown_memory(self, action_type: Optional[ActionType] = None) -> None:
        self.cooldown.clear(crop=self.config.crop, action_type=action_type)

    def pending_approvals(self) -> List[ApprovalRecord]:
        return self.hitl.pending(crop=self.config.crop)

    def approval_history(self, limit: int = 25, status: Optional[str] = None) -> List[Dict[str, Any]]:
        return self.log_store.recent_approvals(limit=limit, crop=self.config.crop, status=status)

    def decision_history(self, limit: int = 25) -> List[Dict[str, Any]]:
        return self.log_store.recent_decisions(limit=limit, crop=self.config.crop)

    # ---- Doğrudan RAG Soru-Cevap ----
    def ask_knowledge_base(self, question: str, crop: Optional[str] = None, k: int = 4) -> Dict[str, Any]:
        vs = self.pipeline.vector_store
        if vs is None:
            return {
                "answer": "Vektör deposu şu anda yüklü değil.",
                "citations": [],
                "evidences": [],
            }
        ans = vs.answer(question, crop=crop or self.config.crop, k=k)
        return {
            "answer": ans.text,
            "citations": ans.citations,
            "evidences": [
                {
                    "ref": e.ref,
                    "source": e.source,
                    "section": e.section,
                    "score": e.score,
                    "text": e.text,
                }
                for e in ans.response.evidences
            ],
        }

    # ---- Sabit Takvim Karşılaştırma Simülasyonu ----
    def run_schedule_comparison(
        self,
        crop: Optional[str] = None,
        stage: Optional[str] = None,
        days: int = 21,
        area_da: Optional[float] = None,
        climate_profile: str = "degisken",
        fixed_schedule: Optional[FixedScheduleConfig] = None,
        seed: int = 42,
    ) -> BenchmarkResult:
        res = run_benchmark(
            crop=crop or self.config.crop,
            stage=stage or self.config.stage_obj.key,
            days=days,
            area_da=area_da if area_da is not None else self.config.area_da,
            climate_profile=climate_profile,
            fixed_schedule=fixed_schedule,
            cooldown_config=self.cooldown_config,
            irrigation_efficiency=self.config.irrigation_efficiency,
            seed=seed,
        )
        self.last_benchmark = res
        return res

    def close(self) -> None:
        self.log_store.close()
