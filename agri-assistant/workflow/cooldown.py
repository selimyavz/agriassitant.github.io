"""FAZ 4: Cooldown (Bekleme Süresi) ve Durum Hafızası.

Aynı eylemin (sulama / gübreleme) gereksiz yere arka arkaya önerilip uygulanmasını önler:
  * Son onaylanan/uygulanan eylemin zaman damgasını ve o andaki sensör değerlerini
    (toprak nemi, N, P, K, EC, pH) SQLite (`LogStore`) ve/veya bellek üzerinde saklar.
  * Belirlenen bekleme süresi (`cooldown_hours`) dolmadan aynı eylem tekrar önerilirse:
      - Toprak nemi veya NPK besin değerlerinde kritik eşik kadar düşüş olmuşsa (veya nem
        yeni olarak kritik stres sınırının altına inmişse) cooldown kırılır (`broken_by_threshold`)
        ve yeni öneriye izin verilir.
      - Anlamlı bir değişim yoksa öneri bastırılır (`active`, `suppressed=True`) ya da
        politikaya göre uyarılır (`warn_only`).
  * Süre dolmuşsa (`expired`) yeni öneriye izin verilir.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Any, Dict, Literal, Optional, Tuple

from pydantic import BaseModel, ConfigDict, Field

from agents.schemas import SensorAssessment
from data.crops import get_crop, normalize_crop_key
from data.logger import LogStore

ActionType = Literal["sulama", "gubreleme"]
CooldownStatus = Literal["disabled", "no_history", "active", "expired", "broken_by_threshold", "warn_only"]


class SensorSnapshot(BaseModel):
    """Karar anındaki toprak sensörü özeti."""
    model_config = ConfigDict(extra="ignore")

    moisture_pct: float = Field(ge=0, le=100)
    n_ppm: float = Field(ge=0)
    p_ppm: float = Field(ge=0)
    k_ppm: float = Field(ge=0)
    ec_ds_m: float = Field(default=0.0, ge=0)
    ph: float = Field(default=7.0, ge=0, le=14)

    @classmethod
    def from_assessment(cls, sensor: SensorAssessment) -> "SensorSnapshot":
        return cls(
            moisture_pct=sensor.moisture_pct,
            n_ppm=sensor.n_ppm,
            p_ppm=sensor.p_ppm,
            k_ppm=sensor.k_ppm,
            ec_ds_m=sensor.ec_ds_m,
            ph=sensor.ph,
        )


@dataclass(frozen=True)
class CooldownConfig:
    enabled: bool = True
    policy: Literal["suppress", "warn"] = "suppress"
    irrigation_cooldown_hours: float = 12.0
    fertilization_cooldown_hours: float = 72.0
    moisture_drop_threshold_pct: float = 4.0
    break_on_critical_moisture_entry: bool = True
    n_drop_threshold_ppm: float = 8.0
    p_drop_threshold_ppm: float = 5.0
    k_drop_threshold_ppm: float = 25.0

    def hours_for(self, action_type: ActionType) -> float:
        return self.irrigation_cooldown_hours if action_type == "sulama" else self.fertilization_cooldown_hours


class ActionMemoryEntry(BaseModel):
    crop: str
    action_type: ActionType
    last_ts: datetime
    stage: Optional[str] = None
    decision_status: str = "approved"
    applied_amount: float = Field(ge=0)
    unit: str
    sensor_snapshot: SensorSnapshot
    details: Dict[str, Any] = Field(default_factory=dict)


class CooldownEvaluation(BaseModel):
    crop: str
    action_type: ActionType
    suppressed: bool
    status: CooldownStatus
    cooldown_hours: float = Field(ge=0)
    elapsed_hours: Optional[float] = None
    remaining_hours: float = Field(default=0.0, ge=0)
    reason: str
    last_applied_ts: Optional[datetime] = None
    last_applied_amount: Optional[float] = None
    deltas: Dict[str, float] = Field(default_factory=dict)


class CooldownManager:
    """Son uygulanan eylemleri izler ve yeni öneriler için cooldown kontrolü yapar."""

    def __init__(self, config: Optional[CooldownConfig] = None, log_store: Optional[LogStore] = None):
        self.cfg = config or CooldownConfig()
        self.log_store = log_store
        self._memory: Dict[Tuple[str, str], ActionMemoryEntry] = {}

    def record_applied(
        self,
        crop: str,
        action_type: ActionType,
        applied_amount: float,
        unit: str,
        sensor_snapshot: SensorSnapshot,
        ts: Optional[datetime] = None,
        stage: Optional[str] = None,
        decision_status: str = "approved",
        details: Optional[Dict[str, Any]] = None,
    ) -> ActionMemoryEntry:
        crop_key = normalize_crop_key(crop)
        when = ts or datetime.now()
        entry = ActionMemoryEntry(
            crop=crop_key,
            action_type=action_type,
            last_ts=when,
            stage=stage,
            decision_status=decision_status,
            applied_amount=round(float(applied_amount), 2),
            unit=unit,
            sensor_snapshot=sensor_snapshot,
            details=dict(details or {}),
        )
        self._memory[(crop_key, action_type)] = entry
        if self.log_store is not None:
            self.log_store.save_action_memory(
                crop=crop_key,
                action_type=action_type,
                applied_amount=entry.applied_amount,
                unit=unit,
                decision_status=decision_status,
                stage=stage,
                sensor_snapshot=sensor_snapshot.model_dump(),
                details=entry.details,
                ts=when,
            )
        return entry

    def get_last_state(self, crop: str, action_type: ActionType) -> Optional[ActionMemoryEntry]:
        crop_key = normalize_crop_key(crop)
        if self.log_store is not None:
            row = self.log_store.get_action_memory(crop_key, action_type)
            if row is not None:
                snap = SensorSnapshot(
                    moisture_pct=row["moisture"] if row["moisture"] is not None else 0.0,
                    n_ppm=row["n"] if row["n"] is not None else 0.0,
                    p_ppm=row["p"] if row["p"] is not None else 0.0,
                    k_ppm=row["k"] if row["k"] is not None else 0.0,
                    ec_ds_m=row["ec"] if row["ec"] is not None else 0.0,
                    ph=row["ph"] if row["ph"] is not None else 7.0,
                )
                entry = ActionMemoryEntry(
                    crop=row["crop"],
                    action_type=row["action_type"],
                    last_ts=datetime.fromisoformat(row["last_ts"]),
                    stage=row.get("stage"),
                    decision_status=row["decision_status"],
                    applied_amount=float(row["applied_amount"]),
                    unit=row["unit"],
                    sensor_snapshot=snap,
                    details=row.get("details") or {},
                )
                self._memory[(crop_key, action_type)] = entry
                return entry
        return self._memory.get((crop_key, action_type))

    def clear(self, crop: Optional[str] = None, action_type: Optional[ActionType] = None) -> None:
        crop_key = normalize_crop_key(crop) if crop else None
        if crop_key and action_type:
            self._memory.pop((crop_key, action_type), None)
        elif crop_key:
            for k in [k for k in self._memory if k[0] == crop_key]:
                self._memory.pop(k, None)
        else:
            self._memory.clear()
        if self.log_store is not None:
            self.log_store.clear_action_memory(crop_key, action_type)

    def evaluate(
        self,
        crop: str,
        action_type: ActionType,
        current_sensor: SensorSnapshot,
        now: Optional[datetime] = None,
    ) -> CooldownEvaluation:
        crop_obj = get_crop(crop)
        crop_key = crop_obj.key
        cd_hours = max(0.0, float(self.cfg.hours_for(action_type)))
        when = now or datetime.now()

        if not self.cfg.enabled or cd_hours <= 0.0:
            return CooldownEvaluation(
                crop=crop_key, action_type=action_type, suppressed=False,
                status="disabled", cooldown_hours=cd_hours,
                reason="Cooldown devre dışı.",
            )

        prev = self.get_last_state(crop_key, action_type)
        if prev is None:
            return CooldownEvaluation(
                crop=crop_key, action_type=action_type, suppressed=False,
                status="no_history", cooldown_hours=cd_hours,
                reason="Önceki uygulama kaydı yok; öneriye izin verildi.",
            )

        raw_elapsed = (when - prev.last_ts).total_seconds() / 3600.0
        deltas = self._compute_deltas(action_type, prev.sensor_snapshot, current_sensor)

        if raw_elapsed < 0:
            return CooldownEvaluation(
                crop=crop_key,
                action_type=action_type,
                suppressed=False,
                status="expired",
                cooldown_hours=cd_hours,
                elapsed_hours=None,
                remaining_hours=0.0,
                reason=(
                    f"Kayıtlı son '{action_type}' zaman damgası ({prev.last_ts.strftime('%Y-%m-%d %H:%M')}) "
                    f"mevcut saatten ({when.strftime('%Y-%m-%d %H:%M')}) ileri olduğu için cooldown kilitlenmedi."
                ),
                last_applied_ts=prev.last_ts,
                last_applied_amount=prev.applied_amount,
                deltas=deltas,
            )

        elapsed = raw_elapsed

        if elapsed >= cd_hours:
            return CooldownEvaluation(
                crop=crop_key, action_type=action_type, suppressed=False,
                status="expired", cooldown_hours=cd_hours,
                elapsed_hours=round(elapsed, 2), remaining_hours=0.0,
                reason=f"Bekleme süresi doldu ({elapsed:.1f} >= {cd_hours:g} saat); yeni öneriye izin verildi.",
                last_applied_ts=prev.last_ts, last_applied_amount=prev.applied_amount,
                deltas=deltas,
            )

        breaks = self._check_threshold_breaks(crop_obj.critical_moisture, action_type, prev.sensor_snapshot, current_sensor, deltas)
        if breaks:
            return CooldownEvaluation(
                crop=crop_key, action_type=action_type, suppressed=False,
                status="broken_by_threshold", cooldown_hours=cd_hours,
                elapsed_hours=round(elapsed, 2), remaining_hours=0.0,
                reason=(f"Bekleme süresi dolmadı ({elapsed:.1f}/{cd_hours:g} saat), ancak kritik eşik "
                        f"değişimi nedeniyle cooldown kırıldı: {'; '.join(breaks)}."),
                last_applied_ts=prev.last_ts, last_applied_amount=prev.applied_amount,
                deltas=deltas,
            )

        rem = round(cd_hours - elapsed, 2)
        if self.cfg.policy == "warn":
            return CooldownEvaluation(
                crop=crop_key, action_type=action_type, suppressed=False,
                status="warn_only", cooldown_hours=cd_hours,
                elapsed_hours=round(elapsed, 2), remaining_hours=rem,
                reason=(f"Cooldown uyarısı: son '{action_type}' işleminden bu yana {elapsed:.1f} saat geçti "
                        f"(kalan {rem:.1f} saat) ve sensör değerlerinde eşik üstü değişim yok."),
                last_applied_ts=prev.last_ts, last_applied_amount=prev.applied_amount,
                deltas=deltas,
            )

        return CooldownEvaluation(
            crop=crop_key, action_type=action_type, suppressed=True,
            status="active", cooldown_hours=cd_hours,
            elapsed_hours=round(elapsed, 2), remaining_hours=rem,
            reason=(f"Cooldown aktif: son '{action_type}' işleminden bu yana {elapsed:.1f} saat geçti "
                    f"(kalan {rem:.1f} saat) ve sensör değerlerinde anlamlı eşik değişimi yok; öneri bastırıldı."),
            last_applied_ts=prev.last_ts, last_applied_amount=prev.applied_amount,
            deltas=deltas,
        )

    @staticmethod
    def _compute_deltas(
        action_type: ActionType, prev: SensorSnapshot, cur: SensorSnapshot
    ) -> Dict[str, float]:
        if action_type == "sulama":
            return {"moisture_drop_pct": round(prev.moisture_pct - cur.moisture_pct, 2)}
        return {
            "n_drop_ppm": round(prev.n_ppm - cur.n_ppm, 2),
            "p_drop_ppm": round(prev.p_ppm - cur.p_ppm, 2),
            "k_drop_ppm": round(prev.k_ppm - cur.k_ppm, 2),
        }

    def _check_threshold_breaks(
        self,
        critical_moisture: float,
        action_type: ActionType,
        prev: SensorSnapshot,
        cur: SensorSnapshot,
        deltas: Dict[str, float],
    ) -> list[str]:
        reasons: list[str] = []
        if action_type == "sulama":
            drop = deltas["moisture_drop_pct"]
            if drop >= self.cfg.moisture_drop_threshold_pct:
                reasons.append(f"toprak nemi %{drop:.1f} düştü (eşik %{self.cfg.moisture_drop_threshold_pct:g})")
            if (
                self.cfg.break_on_critical_moisture_entry
                and prev.moisture_pct >= critical_moisture
                and cur.moisture_pct < critical_moisture
            ):
                reasons.append(
                    f"toprak nemi kritik sınırın (%{critical_moisture:g}) altına indi (%{cur.moisture_pct:.1f})"
                )
        else:
            if deltas["n_drop_ppm"] >= self.cfg.n_drop_threshold_ppm:
                reasons.append(f"azot (N) {deltas['n_drop_ppm']:.1f} mg/kg düştü (eşik {self.cfg.n_drop_threshold_ppm:g})")
            if deltas["p_drop_ppm"] >= self.cfg.p_drop_threshold_ppm:
                reasons.append(f"fosfor (P) {deltas['p_drop_ppm']:.1f} mg/kg düştü (eşik {self.cfg.p_drop_threshold_ppm:g})")
            if deltas["k_drop_ppm"] >= self.cfg.k_drop_threshold_ppm:
                reasons.append(f"potasyum (K) {deltas['k_drop_ppm']:.1f} mg/kg düştü (eşik {self.cfg.k_drop_threshold_ppm:g})")
        return reasons
