"""Orkestrasyon katmanı: sabit iş akışı (FAZ 3 + FAZ 4 Cooldown & HITL Onay)

    1. Veri Getirme          : hava durumu + IoT sensör -> İklim Ajanı, Sensör Analiz Ajanı
    2. Vektör Tarama         : RAG Ajanı (ChromaDB) -> kaynaklı zirai öneriler
    3. Doz Hesaplama         : tools/calculator.py (FAO-56) -> deterministik sulama + gübre planı
    4. Cooldown ve HITL Onay : durum hafızası / bekleme süresi kontrolü + kullanıcı onay katmanı
    5. Günlük Rapor          : DailyReport (Pydantic) + Markdown + karar logu (SQLite)

Her adım izole edilir: bir adım hata verirse rapora `error` olarak işlenir ve akış devam eder.
Sayısal baz dozlar yalnızca 3. adımdaki deterministik hesaplayıcıdan gelir; FAZ 4'te kullanıcı
onaylayabilir, reddedebilir veya dozu düzenleyebilir.
"""
from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from datetime import date, datetime, time as dt_time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Protocol, Sequence

from agents.climate_agent import ClimateAgent
from agents.llm import get_llm
from agents.rag_agent import RAGAgent
from agents.schemas import AgronomicGuidance, ClimateAssessment, SensorAssessment
from agents.sensor_agent import SensorAgent
from data.crops import Crop, Stage, get_crop
from data.logger import LogStore
from tools import calculator as calc
from tools.calculator import SoilProperties
from tools.iot_mock import SoilSensorSimulator
from tools.weather import WeatherService
from workflow.cooldown import CooldownConfig, CooldownEvaluation, CooldownManager, SensorSnapshot
from workflow.hitl import ApprovalHandler, ApprovalProposal, ApprovalRecord, HITLManager, UserDecision
from workflow.report import ActionItem, DailyReport, StepRecord

logger = logging.getLogger(__name__)
AUTO = "auto"


def _is_auto(value: Any) -> bool:
    return isinstance(value, str) and value == AUTO


# ----------------------------------------------------------------------------
# Yapılandırma ve veri kaynakları
# ----------------------------------------------------------------------------
@dataclass
class FieldConfig:
    crop: str = "domates"
    stage: Optional[str] = None               # verilmezse days_since_sowing'den bulunur
    days_since_sowing: Optional[int] = None
    area_da: float = 1.0
    latitude: float = 40.19                   # Bursa
    longitude: float = 29.06
    elevation_m: float = 100.0
    soil: SoilProperties = field(default_factory=SoilProperties)
    irrigation_efficiency: float = 0.90       # damla sulama
    fertilizer_splits: int = 1

    def __post_init__(self) -> None:
        self.crop_obj: Crop = get_crop(self.crop)
        self.crop = self.crop_obj.key
        if self.stage is None and self.days_since_sowing is None:
            raise ValueError("stage veya days_since_sowing verilmelidir")
        if self.days_since_sowing is not None and self.days_since_sowing < 0:
            raise ValueError("days_since_sowing >= 0 olmalı")
        if self.area_da <= 0:
            raise ValueError("area_da > 0 olmalı")

    @property
    def stage_obj(self) -> Stage:
        if self.stage:
            return self.crop_obj.stage(self.stage)
        return self.crop_obj.stage_for_day(self.days_since_sowing)  # type: ignore[arg-type]


class SensorSource(Protocol):
    def get_readings(self) -> List[Dict[str, Any]]: ...


class SimulatedSensorSource:
    """FAZ 1 simülatöründen son `hours` saatlik okumaları üretir; eylemleri simülatöre uygular."""

    def __init__(self, simulator: Optional[SoilSensorSimulator] = None, hours: float = 24,
                 step_minutes: float = 60):
        self.sim = simulator or SoilSensorSimulator(seed=42)
        self.hours, self.step_minutes = hours, step_minutes

    def get_readings(self) -> List[Dict[str, Any]]:
        return list(self.sim.run(self.hours, self.step_minutes))

    def apply_irrigation(self, net_mm: float) -> None:
        self.sim.irrigate(net_mm)

    def apply_fertilizer(self, n: float, p2o5: float, k2o: float) -> None:
        self.sim.fertilize(n, p2o5, k2o)


class StaticSensorSource:
    """Hazır okuma listesi (test / log tekrar oynatma)."""

    def __init__(self, readings: Sequence[Dict[str, Any]]):
        self.readings = list(readings)

    def get_readings(self) -> List[Dict[str, Any]]:
        return list(self.readings)


# ----------------------------------------------------------------------------
# Pipeline
# ----------------------------------------------------------------------------
@dataclass
class PipelineState:
    climate: Optional[ClimateAssessment] = None
    sensor: Optional[SensorAssessment] = None
    guidance: Optional[AgronomicGuidance] = None
    irrigation: Optional[calc.IrrigationPlan] = None
    fertilization: Optional[calc.FertilizerPlan] = None
    cooldowns: List[CooldownEvaluation] = field(default_factory=list)
    approvals: List[ApprovalRecord] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    steps: List[StepRecord] = field(default_factory=list)

    def cooldown_for(self, action_type: str) -> Optional[CooldownEvaluation]:
        return next((c for c in self.cooldowns if c.action_type == action_type), None)

    def approval_for(self, action_type: str) -> Optional[ApprovalRecord]:
        return next((a for a in self.approvals if a.action_type == action_type), None)


class AgriPipeline:
    def __init__(
        self,
        config: FieldConfig,
        weather: Optional[WeatherService] = None,
        sensor_source: Optional[SensorSource] = None,
        vector_store: Any = AUTO,
        llm: Any = AUTO,
        log_store: Optional[LogStore] = None,
        reports_dir: Optional[str | Path] = None,
        require_approval: Optional[bool] = None,
        approval_handler: Optional[ApprovalHandler] = None,
        cooldown_config: Optional[CooldownConfig] = None,
        cooldown_manager: Optional[CooldownManager] = None,
        hitl_manager: Optional[HITLManager] = None,
    ):
        self.config = config
        self.weather = weather or WeatherService()
        self.sensor_source = sensor_source or SimulatedSensorSource()
        self.llm = get_llm() if _is_auto(llm) else llm
        self.vector_store = self._default_store() if _is_auto(vector_store) else vector_store
        self.log_store = log_store
        self.reports_dir = Path(reports_dir) if reports_dir else None

        if require_approval is None:
            self.require_approval = (approval_handler is not None) or (hitl_manager is not None)
        else:
            self.require_approval = bool(require_approval)

        self.cooldown = cooldown_manager or CooldownManager(config=cooldown_config, log_store=self.log_store)
        self.hitl = hitl_manager or HITLManager(log_store=self.log_store, handler=approval_handler)

        self.climate_agent = ClimateAgent(self.llm)
        self.sensor_agent = SensorAgent(self.llm)
        self.rag_agent = RAGAgent(self.vector_store, self.llm)
        self._sync_simulator_root_depth()

    def _sync_simulator_root_depth(self) -> None:
        sim = getattr(self.sensor_source, "sim", None)
        if isinstance(sim, SoilSensorSimulator):
            sim.set_root_depth(calc.root_depth(self.config.crop_obj, self.config.stage_obj.key))

    def set_llm(self, llm: Any = AUTO) -> Optional[Any]:
        """Pipeline ve alt ajanların LLM örneğini çalışma zamanında günceller."""
        resolved = get_llm() if _is_auto(llm) else llm
        self.llm = resolved
        self.climate_agent.llm = resolved
        self.sensor_agent.llm = resolved
        self.rag_agent.llm = resolved
        return resolved

    @staticmethod
    def _default_store() -> Any:
        try:
            from rag.vector_store import get_vector_store
            return get_vector_store()
        except Exception as e:  # chromadb/langchain yok veya indeksleme hatası
            logger.warning("Vektör deposu açılamadı, RAG adımı atlanacak: %s", e)
            return None

    # ---- adım çalıştırıcı ----
    @staticmethod
    def _step(state: PipelineState, name: str, fn: Callable[[], str]) -> None:
        t0 = time.perf_counter()
        try:
            detail = fn() or ""
            status = "ok"
            if detail.startswith("FALLBACK:"):
                status, detail = "fallback", detail[len("FALLBACK:"):].strip()
            elif detail.startswith("SKIPPED:"):
                status, detail = "skipped", detail[len("SKIPPED:"):].strip()
        except Exception as e:
            logger.exception("Adım başarısız: %s", name)
            status, detail = "error", f"{type(e).__name__}: {e}"
            state.warnings.append(f"'{name}' adımı başarısız: {e}")
        state.steps.append(StepRecord(name=name, status=status,
                                      duration_ms=round((time.perf_counter() - t0) * 1000, 1), detail=detail))

    # ---- 1. Veri Getirme ----
    def _fetch(self, st: PipelineState, day_of_year: int) -> str:
        cfg, stage = self.config, self.config.stage_obj
        current = self.weather.get_current(cfg.latitude, cfg.longitude)
        forecast = self.weather.get_forecast(cfg.latitude, cfg.longitude, hours=24)
        st.climate = self.climate_agent.run(current, forecast, cfg.crop, stage.key, cfg.latitude,
                                            day_of_year, cfg.elevation_m)
        readings = self.sensor_source.get_readings()
        if self.log_store:
            for r in readings:
                try:
                    self.log_store.log_sensor(r, crop=cfg.crop)
                except Exception as e:
                    logger.warning("Sensör logu yazılamadı: %s", e)
        try:
            st.sensor = self.sensor_agent.run(readings, cfg.crop, stage.key)
        except ValueError as e:
            st.warnings.append(f"Sensör verisi kullanılamadı: {e}")

        fb = []
        if st.climate.is_fallback_data:
            fb.append("hava durumu mock")
        if self.llm is not None and (st.climate.generated_by == "rule" or (st.sensor and st.sensor.generated_by == "rule")):
            fb.append("LLM yedeğe düştü")
        if st.sensor is None:
            fb.append("sensör verisi yok")
        detail = f"{len(forecast)} tahmin noktası, {len(readings)} sensör okuması"
        return f"FALLBACK: {detail}; {', '.join(fb)}" if fb else detail

    # ---- 2. Vektör Tarama ----
    def _scan(self, st: PipelineState) -> str:
        stage = self.config.stage_obj
        st.guidance = self.rag_agent.run(self.config.crop, stage.key, st.climate, st.sensor)
        if self.vector_store is None:
            return "SKIPPED: vektör deposu yok"
        detail = f"{len(st.guidance.queries)} sorgu, {len(st.guidance.sources)} kaynak, {len(st.guidance.points)} öneri"
        if self.llm is not None and st.guidance.generated_by == "rule":
            return "FALLBACK: " + detail + "; LLM yedeğe düştü"
        return detail

    # ---- 3. Doz Hesaplama ----
    def _dose(self, st: PipelineState) -> str:
        cfg, stage = self.config, self.config.stage_obj
        if st.sensor is None:
            return "SKIPPED: sensör verisi olmadan doz hesaplanamaz"
        if st.climate is not None:
            et0, rain = st.climate.et0_mm, st.climate.rain_forecast_mm
        else:
            et0, rain = 5.0, 0.0
            st.warnings.append("İklim verisi yok; ET0 = 5 mm/gün varsayıldı.")
        st.irrigation = calc.irrigation_requirement(
            cfg.crop, stage.key, st.sensor.moisture_pct, et0, rain, cfg.soil,
            cfg.irrigation_efficiency, cfg.area_da)
        st.fertilization = calc.fertilizer_plan(
            cfg.crop, stage.key, st.sensor.n_ppm, st.sensor.p_ppm, st.sensor.k_ppm, st.sensor.ec_ds_m,
            st.sensor.ph, cfg.area_da, cfg.fertilizer_splits)
        return (f"sulama: {'evet' if st.irrigation.irrigate else 'hayır'} ({st.irrigation.gross_mm} mm brüt), "
                f"gübre: {len(st.fertilization.products_kg_da)} ürün")

    # ---- 4. Cooldown & HITL Onay ----
    def _control_and_approve(self, st: PipelineState, decision_ts: datetime) -> str:
        cfg, stage = self.config, self.config.stage_obj
        if st.sensor is None or (st.irrigation is None and st.fertilization is None):
            return "SKIPPED: sensör veya doz verisi yok"

        snap = SensorSnapshot.from_assessment(st.sensor)
        summary_parts: List[str] = []

        # 4a. Sulama Cooldown + HITL
        if st.irrigation is not None and st.irrigation.irrigate:
            ip = st.irrigation
            cd_irr = self.cooldown.evaluate(cfg.crop, "sulama", snap, now=decision_ts)
            st.cooldowns.append(cd_irr)
            if cd_irr.suppressed:
                st.warnings.append(cd_irr.reason)
                summary_parts.append("sulama:bastırıldı(cooldown)")
            else:
                if cd_irr.status in ("broken_by_threshold", "warn_only"):
                    st.warnings.append(cd_irr.reason)
                if self.require_approval:
                    prop = ApprovalProposal(
                        created_ts=decision_ts,
                        crop=cfg.crop,
                        stage=stage.key,
                        action_type="sulama",
                        proposed_amount=ip.gross_mm,
                        unit="mm (brüt)",
                        proposed_details={
                            "net_mm": ip.net_mm,
                            "gross_mm": ip.gross_mm,
                            "efficiency": cfg.irrigation_efficiency,
                            "area_da": cfg.area_da,
                            "volume_m3_per_da": ip.volume_m3_per_da,
                            "total_volume_m3": ip.total_volume_m3,
                        },
                        system_reason=" ".join(ip.reasons),
                        sensor_snapshot=snap,
                    )
                    rec = self.hitl.submit(prop, decided_ts=decision_ts)
                    st.approvals.append(rec)
                    if rec.is_executable:
                        self.cooldown.record_applied(
                            crop=cfg.crop,
                            action_type="sulama",
                            applied_amount=rec.effective_amount,
                            unit=rec.unit,
                            sensor_snapshot=snap,
                            ts=rec.decided_ts or decision_ts,
                            stage=stage.key,
                            decision_status=rec.status,
                            details=rec.effective_details,
                        )
                    summary_parts.append(f"sulama:{rec.status}")
                else:
                    self.cooldown.record_applied(
                        crop=cfg.crop,
                        action_type="sulama",
                        applied_amount=ip.gross_mm,
                        unit="mm (brüt)",
                        sensor_snapshot=snap,
                        ts=decision_ts,
                        stage=stage.key,
                        decision_status="auto",
                        details=ip.to_dict(),
                    )
                    summary_parts.append("sulama:otomatik")

        # 4b. Gübreleme Cooldown + HITL
        postponed = bool(st.climate and st.climate.postpone_fertilization)
        if st.fertilization is not None and st.fertilization.products_kg_da and not postponed:
            fp = st.fertilization
            cd_fert = self.cooldown.evaluate(cfg.crop, "gubreleme", snap, now=decision_ts)
            st.cooldowns.append(cd_fert)
            if cd_fert.suppressed:
                st.warnings.append(cd_fert.reason)
                summary_parts.append("gübre:bastırıldı(cooldown)")
            else:
                if cd_fert.status in ("broken_by_threshold", "warn_only"):
                    st.warnings.append(cd_fert.reason)
                if self.require_approval:
                    total_prod = round(sum(fp.products_kg_da.values()), 2)
                    prop = ApprovalProposal(
                        created_ts=decision_ts,
                        crop=cfg.crop,
                        stage=stage.key,
                        action_type="gubreleme",
                        proposed_amount=total_prod,
                        unit="kg/da",
                        proposed_details={
                            "nutrients_kg_da": dict(fp.nutrients_kg_da),
                            "products_kg_da": dict(fp.products_kg_da),
                            "products_total_kg": dict(fp.products_total_kg),
                            "per_application_kg_da": dict(fp.per_application_kg_da),
                            "splits": fp.splits,
                            "area_da": cfg.area_da,
                        },
                        system_reason="Saf besin: " + ", ".join(f"{k} {v:g} kg/da" for k, v in fp.nutrients_kg_da.items()),
                        sensor_snapshot=snap,
                    )
                    rec = self.hitl.submit(prop, decided_ts=decision_ts)
                    st.approvals.append(rec)
                    if rec.is_executable:
                        self.cooldown.record_applied(
                            crop=cfg.crop,
                            action_type="gubreleme",
                            applied_amount=rec.effective_amount,
                            unit=rec.unit,
                            sensor_snapshot=snap,
                            ts=rec.decided_ts or decision_ts,
                            stage=stage.key,
                            decision_status=rec.status,
                            details=rec.effective_details,
                        )
                    summary_parts.append(f"gübre:{rec.status}")
                else:
                    total_prod = round(sum(fp.products_kg_da.values()), 2)
                    self.cooldown.record_applied(
                        crop=cfg.crop,
                        action_type="gubreleme",
                        applied_amount=total_prod,
                        unit="kg/da",
                        sensor_snapshot=snap,
                        ts=decision_ts,
                        stage=stage.key,
                        decision_status="auto",
                        details=fp.to_dict(),
                    )
                    summary_parts.append("gübre:otomatik")
        elif st.fertilization is not None and st.fertilization.products_kg_da and postponed:
            summary_parts.append("gübre:ertelendi(yağış)")

        return ", ".join(summary_parts) if summary_parts else "önerilen aktif eylem yok"

    # ---- 5. Günlük Rapor ----
    def _actions(self, st: PipelineState) -> List[ActionItem]:
        acts: List[ActionItem] = []
        g = st.guidance
        timing = st.climate.irrigation_timing if st.climate else None

        # Sulama eylemi
        if st.irrigation is not None:
            ip = st.irrigation
            cd_irr = st.cooldown_for("sulama")
            ap_irr = st.approval_for("sulama")
            cites_irr = g.citations_for("sulama") if g else []

            if not ip.irrigate:
                acts.append(ActionItem(kind="bilgi", title="Sulama gerekmiyor", reason=" ".join(ip.reasons)))
            elif cd_irr and cd_irr.suppressed:
                acts.append(ActionItem(
                    kind="bilgi",
                    title="Sulama bastırıldı (Cooldown aktif)",
                    amount=ip.gross_mm,
                    unit="mm (brüt)",
                    reason=cd_irr.reason,
                    citations=cites_irr,
                    approval_status="suppressed",
                ))
            elif ap_irr is not None:
                det = ap_irr.effective_details
                vol = det.get("total_volume_m3", ip.total_volume_m3)
                if ap_irr.status == "pending":
                    acts.append(ActionItem(
                        kind="sulama",
                        title=f"Sulama (ONAY BEKLİYOR - {vol:g} m³ toplam)",
                        amount=ap_irr.proposed_amount,
                        unit=ap_irr.unit,
                        timing=timing,
                        reason=" ".join(ip.reasons),
                        citations=cites_irr,
                        approval_id=ap_irr.approval_id,
                        approval_status="pending",
                    ))
                elif ap_irr.status == "approved":
                    reason = " ".join(ip.reasons) + (f" [Onay: {ap_irr.user_reason}]" if ap_irr.user_reason else "")
                    acts.append(ActionItem(
                        kind="sulama",
                        title=f"Sulama (ONAYLANDI - {vol:g} m³ toplam)",
                        amount=ap_irr.effective_amount,
                        unit=ap_irr.unit,
                        timing=timing,
                        reason=reason,
                        citations=cites_irr,
                        approval_id=ap_irr.approval_id,
                        approval_status="approved",
                    ))
                elif ap_irr.status == "modified":
                    reason = (
                        f"Önerilen {ap_irr.proposed_amount:g} -> düzenlenen {ap_irr.effective_amount:g} {ap_irr.unit}."
                        + (f" Gerekçe: {ap_irr.user_reason}" if ap_irr.user_reason else "")
                    )
                    acts.append(ActionItem(
                        kind="sulama",
                        title=f"Sulama (DOZ DÜZENLENDİ - {vol:g} m³ toplam)",
                        amount=ap_irr.effective_amount,
                        unit=ap_irr.unit,
                        timing=timing,
                        reason=reason,
                        citations=cites_irr,
                        approval_id=ap_irr.approval_id,
                        approval_status="modified",
                    ))
                else:  # rejected
                    acts.append(ActionItem(
                        kind="bilgi",
                        title="Sulama (REDDEDİLDİ)",
                        amount=0.0,
                        unit=ap_irr.unit,
                        reason=ap_irr.user_reason or "Kullanıcı tarafından reddedildi.",
                        citations=cites_irr,
                        approval_id=ap_irr.approval_id,
                        approval_status="rejected",
                    ))
            else:
                acts.append(ActionItem(
                    kind="sulama",
                    title=f"Sulama ({ip.total_volume_m3:g} m³ toplam)",
                    amount=ip.gross_mm,
                    unit="mm (brüt)",
                    timing=timing,
                    reason=" ".join(ip.reasons),
                    citations=cites_irr,
                    approval_status="auto",
                ))

        # Gübreleme eylemi
        if st.fertilization is not None and st.fertilization.products_kg_da:
            fp = st.fertilization
            postponed = bool(st.climate and st.climate.postpone_fertilization)
            cd_fert = st.cooldown_for("gubreleme")
            ap_fert = st.approval_for("gubreleme")
            cites_fert = g.citations_for("gubreleme") if g else []
            fert_timing = (
                "Yoğun yağış bekleniyor; yağıştan 1-2 gün sonra uygulayın"
                if postponed
                else "Sulama ile birlikte (fertigasyon) veya sabah serinliğinde"
            )

            if postponed:
                products = ", ".join(f"{k} {v:g} kg/da" for k, v in fp.products_kg_da.items())
                acts.append(ActionItem(
                    kind="gubreleme",
                    title=f"Gübreleme (ERTELENDİ): {products}",
                    timing=fert_timing,
                    reason=(
                        "Saf besin: " + ", ".join(f"{k} {v:g} kg/da" for k, v in fp.nutrients_kg_da.items())
                        + (f"; {fp.splits} uygulamaya bölünmeli" if fp.splits > 1 else "")
                    ),
                    citations=cites_fert,
                    approval_status="postponed",
                ))
            elif cd_fert and cd_fert.suppressed:
                acts.append(ActionItem(
                    kind="bilgi",
                    title="Gübreleme bastırıldı (Cooldown aktif)",
                    amount=round(sum(fp.products_kg_da.values()), 2),
                    unit="kg/da",
                    reason=cd_fert.reason,
                    citations=cites_fert,
                    approval_status="suppressed",
                ))
            elif ap_fert is not None:
                det = ap_fert.effective_details
                prods_map = det.get("products_kg_da", fp.products_kg_da)
                nuts_map = det.get("nutrients_kg_da", fp.nutrients_kg_da)
                products = ", ".join(f"{k} {v:g} kg/da" for k, v in prods_map.items())
                base_reason = (
                    "Saf besin: " + ", ".join(f"{k} {v:g} kg/da" for k, v in nuts_map.items())
                    + (f"; {fp.splits} uygulamaya bölünmeli" if fp.splits > 1 else "")
                )
                if ap_fert.status == "pending":
                    acts.append(ActionItem(
                        kind="gubreleme",
                        title=f"Gübreleme (ONAY BEKLİYOR): {products}",
                        amount=ap_fert.proposed_amount,
                        unit=ap_fert.unit,
                        timing=fert_timing,
                        reason=base_reason,
                        citations=cites_fert,
                        approval_id=ap_fert.approval_id,
                        approval_status="pending",
                    ))
                elif ap_fert.status == "approved":
                    reason = base_reason + (f" [Onay: {ap_fert.user_reason}]" if ap_fert.user_reason else "")
                    acts.append(ActionItem(
                        kind="gubreleme",
                        title=f"Gübreleme (ONAYLANDI): {products}",
                        amount=ap_fert.effective_amount,
                        unit=ap_fert.unit,
                        timing=fert_timing,
                        reason=reason,
                        citations=cites_fert,
                        approval_id=ap_fert.approval_id,
                        approval_status="approved",
                    ))
                elif ap_fert.status == "modified":
                    reason = (
                        f"Önerilen {ap_fert.proposed_amount:g} -> düzenlenen {ap_fert.effective_amount:g} {ap_fert.unit}. "
                        f"{base_reason}" + (f" Gerekçe: {ap_fert.user_reason}" if ap_fert.user_reason else "")
                    )
                    acts.append(ActionItem(
                        kind="gubreleme",
                        title=f"Gübreleme (DOZ DÜZENLENDİ): {products}",
                        amount=ap_fert.effective_amount,
                        unit=ap_fert.unit,
                        timing=fert_timing,
                        reason=reason,
                        citations=cites_fert,
                        approval_id=ap_fert.approval_id,
                        approval_status="modified",
                    ))
                else:  # rejected
                    acts.append(ActionItem(
                        kind="bilgi",
                        title="Gübreleme (REDDEDİLDİ)",
                        amount=0.0,
                        unit=ap_fert.unit,
                        reason=ap_fert.user_reason or "Kullanıcı tarafından reddedildi.",
                        citations=cites_fert,
                        approval_id=ap_fert.approval_id,
                        approval_status="rejected",
                    ))
            else:
                products = ", ".join(f"{k} {v:g} kg/da" for k, v in fp.products_kg_da.items())
                acts.append(ActionItem(
                    kind="gubreleme",
                    title=f"Gübreleme: {products}",
                    timing=fert_timing,
                    reason=(
                        "Saf besin: " + ", ".join(f"{k} {v:g} kg/da" for k, v in fp.nutrients_kg_da.items())
                        + (f"; {fp.splits} uygulamaya bölünmeli" if fp.splits > 1 else "")
                    ),
                    citations=cites_fert,
                    approval_status="auto",
                ))

        if st.climate:
            for r in st.climate.risks:
                if r.severity in ("orta", "yuksek"):
                    acts.append(ActionItem(kind="uyari", title=f"İklim riski: {r.code}", reason=r.message,
                                           citations=g.citations_for("risk") if g else []))
        return acts

    def _report(self, st: PipelineState, report_date: date, decision_ts: datetime, apply_actions: bool) -> DailyReport:
        cfg, stage = self.config, self.config.stage_obj
        warnings = list(st.warnings)
        if st.fertilization:
            warnings += list(st.fertilization.warnings)
        if st.sensor:
            warnings += st.sensor.anomalies
        for src in (st.climate, st.sensor, st.guidance):
            if src is not None:
                warnings += [n for n in src.notes if "LLM kullanılamadı" in n or "mock" in n]
        actions = self._actions(st)

        if self.log_store:
            self._log_decisions(st, stage.key, decision_ts)
        if apply_actions:
            self._apply(st, stage.key, decision_ts)

        return DailyReport(
            report_date=report_date, crop=cfg.crop, crop_name=cfg.crop_obj.name, stage=stage.key,
            stage_name=stage.name, days_since_sowing=cfg.days_since_sowing, area_da=cfg.area_da,
            climate=st.climate, sensor=st.sensor, guidance=st.guidance,
            irrigation=st.irrigation.to_dict() if st.irrigation else None,
            fertilization=st.fertilization.to_dict() if st.fertilization else None,
            approvals=list(st.approvals), cooldowns=list(st.cooldowns),
            hitl_enabled=self.require_approval,
            actions=actions, warnings=list(dict.fromkeys(warnings)), steps=list(st.steps),
            llm_used=any(x is not None and x.generated_by == "llm" for x in (st.climate, st.sensor, st.guidance)),
        )

    def _log_decisions(self, st: PipelineState, stage: str, decision_ts: datetime) -> None:
        """HITL dışı (otomatik, bastırılan veya ertelenen) kararları decision_logs'a yazar.
        HITL kararları HITLManager içinde hem approval_logs hem decision_logs'a yazılmıştır."""
        ctx = {"et0": st.climate.et0_mm if st.climate else None,
               "moisture": st.sensor.moisture_pct if st.sensor else None}

        if st.irrigation is not None:
            cd_irr = st.cooldown_for("sulama")
            ap_irr = st.approval_for("sulama")
            if not st.irrigation.irrigate:
                self.log_store.log_decision(
                    "sulama_yok", crop=self.config.crop, stage=stage,
                    amount=0.0, unit="mm", reasoning=" ".join(st.irrigation.reasons),
                    context=ctx, ts=decision_ts,
                )
            elif cd_irr and cd_irr.suppressed:
                self.log_store.log_decision(
                    "sulama_bastirildi", crop=self.config.crop, stage=stage,
                    amount=st.irrigation.gross_mm, unit="mm", reasoning=cd_irr.reason,
                    context=ctx | {"cooldown": cd_irr.model_dump(mode="json")}, ts=decision_ts,
                )
            elif ap_irr is None:  # require_approval=False
                self.log_store.log_decision(
                    "sulama", crop=self.config.crop, stage=stage,
                    amount=st.irrigation.gross_mm, unit="mm", reasoning=" ".join(st.irrigation.reasons),
                    context=ctx, ts=decision_ts,
                )

        if st.fertilization and st.fertilization.products_kg_da:
            postponed = bool(st.climate and st.climate.postpone_fertilization)
            cd_fert = st.cooldown_for("gubreleme")
            ap_fert = st.approval_for("gubreleme")
            total_amt = round(sum(st.fertilization.products_kg_da.values()), 2)
            if postponed:
                self.log_store.log_decision(
                    "gubreleme_ertelendi", crop=self.config.crop, stage=stage,
                    amount=total_amt, unit="kg/da",
                    reasoning="; ".join(f"{k}: {v}" for k, v in st.fertilization.products_kg_da.items()),
                    context=ctx | {"warnings": list(st.fertilization.warnings)}, ts=decision_ts,
                )
            elif cd_fert and cd_fert.suppressed:
                self.log_store.log_decision(
                    "gubreleme_bastirildi", crop=self.config.crop, stage=stage,
                    amount=total_amt, unit="kg/da", reasoning=cd_fert.reason,
                    context=ctx | {"cooldown": cd_fert.model_dump(mode="json")}, ts=decision_ts,
                )
            elif ap_fert is None:  # require_approval=False
                self.log_store.log_decision(
                    "gubreleme", crop=self.config.crop, stage=stage,
                    amount=total_amt, unit="kg/da",
                    reasoning="; ".join(f"{k}: {v}" for k, v in st.fertilization.products_kg_da.items()),
                    context=ctx | {"warnings": list(st.fertilization.warnings)}, ts=decision_ts,
                )

    def _apply(self, st: PipelineState, stage: str, decision_ts: datetime) -> None:
        """Yalnızca bastırılmamış ve (HITL açıksa) onaylanmış/düzenlenmiş eylemleri sensör kaynağına uygular."""
        src = self.sensor_source

        # Sulama uygulama
        if st.irrigation and st.irrigation.irrigate:
            cd_irr = st.cooldown_for("sulama")
            ap_irr = st.approval_for("sulama")
            if not (cd_irr and cd_irr.suppressed):
                if self.require_approval:
                    if ap_irr is not None and ap_irr.is_executable and hasattr(src, "apply_irrigation"):
                        net_mm = float(ap_irr.effective_details.get("net_mm", st.irrigation.net_mm))
                        src.apply_irrigation(net_mm)
                else:
                    if hasattr(src, "apply_irrigation"):
                        src.apply_irrigation(st.irrigation.net_mm)

        # Gübreleme uygulama
        postponed = bool(st.climate and st.climate.postpone_fertilization)
        if st.fertilization and st.fertilization.products_kg_da and not postponed:
            cd_fert = st.cooldown_for("gubreleme")
            ap_fert = st.approval_for("gubreleme")
            if not (cd_fert and cd_fert.suppressed):
                if self.require_approval:
                    if ap_fert is not None and ap_fert.is_executable and hasattr(src, "apply_fertilizer"):
                        nut = ap_fert.effective_details.get("nutrients_kg_da", st.fertilization.nutrients_kg_da)
                        src.apply_fertilizer(float(nut["N"]), float(nut["P2O5"]), float(nut["K2O"]))
                else:
                    if hasattr(src, "apply_fertilizer"):
                        nut = st.fertilization.nutrients_kg_da
                        src.apply_fertilizer(nut["N"], nut["P2O5"], nut["K2O"])

    # ---- Asenkron (bekleyen) onay çözümleme ----
    def resolve_approval(
        self,
        approval_id: int,
        decision: UserDecision,
        decided_ts: Optional[datetime] = None,
        apply_actions: bool = False,
    ) -> ApprovalRecord:
        """Bekleyen (`pending`) bir HITL önerisini karara bağlar; onaylandı/düzenlendiyse
        durum hafızasını günceller ve istenirse (`apply_actions=True`) sensör kaynağına uygular."""
        rec = self.hitl.resolve(approval_id, decision, decided_ts=decided_ts)
        if rec.is_executable:
            self.cooldown.record_applied(
                crop=rec.crop,
                action_type=rec.action_type,
                applied_amount=rec.effective_amount,
                unit=rec.unit,
                sensor_snapshot=rec.sensor_snapshot,
                ts=rec.decided_ts or datetime.now(),
                stage=rec.stage,
                decision_status=rec.status,
                details=rec.effective_details,
            )
            if apply_actions:
                src = self.sensor_source
                det = rec.effective_details
                if rec.action_type == "sulama" and hasattr(src, "apply_irrigation"):
                    src.apply_irrigation(float(det["net_mm"]))
                elif rec.action_type == "gubreleme" and hasattr(src, "apply_fertilizer"):
                    nut = det["nutrients_kg_da"]
                    src.apply_fertilizer(float(nut["N"]), float(nut["P2O5"]), float(nut["K2O"]))
        return rec

    def _save(self, report: DailyReport) -> None:
        self.reports_dir.mkdir(parents=True, exist_ok=True)
        stem = f"rapor_{report.crop}_{report.report_date.isoformat()}"
        (self.reports_dir / f"{stem}.md").write_text(report.to_markdown(), encoding="utf-8")
        (self.reports_dir / f"{stem}.json").write_text(report.model_dump_json(indent=2), encoding="utf-8")

    @staticmethod
    def _resolve_timestamps(
        report_date: Optional[date],
        reference_time: Optional[datetime],
    ) -> tuple[date, datetime]:
        if reference_time is not None:
            return report_date or reference_time.date(), reference_time
        if report_date is not None:
            return report_date, datetime.combine(report_date, dt_time(12, 0))
        now = datetime.now()
        return now.date(), now

    # ---- giriş noktası ----
    def run(
        self,
        report_date: Optional[date] = None,
        apply_actions: bool = False,
        reference_time: Optional[datetime] = None,
    ) -> DailyReport:
        self._sync_simulator_root_depth()
        eff_date, decision_ts = self._resolve_timestamps(report_date, reference_time)
        doy = eff_date.timetuple().tm_yday
        st = PipelineState()
        self._step(st, "veri_getirme", lambda: self._fetch(st, doy))
        self._step(st, "vektor_tarama", lambda: self._scan(st))
        self._step(st, "doz_hesaplama", lambda: self._dose(st))
        self._step(st, "onay_ve_hafiza", lambda: self._control_and_approve(st, decision_ts))

        holder: Dict[str, DailyReport] = {}

        def build() -> str:
            holder["r"] = self._report(st, eff_date, decision_ts, apply_actions)
            saved = f"; kaydedildi: {self.reports_dir}" if self.reports_dir else ""
            return f"{len(holder['r'].actions)} eylem{saved}"

        self._step(st, "gunluk_rapor", build)
        if "r" in holder:
            report = holder["r"].model_copy(update={"steps": list(st.steps)})
        else:  # rapor adımı da çöktüyse minimal rapor
            stage = self.config.stage_obj
            report = DailyReport(
                report_date=eff_date, crop=self.config.crop, crop_name=self.config.crop_obj.name,
                stage=stage.key, stage_name=stage.name, area_da=self.config.area_da,
                hitl_enabled=self.require_approval, warnings=list(st.warnings), steps=list(st.steps),
            )
        if self.reports_dir and "r" in holder:
            try:
                self._save(report)  # adım kayıtlarını da içeren son hali
            except OSError as e:
                logger.warning("Rapor kaydedilemedi: %s", e)
        return report
