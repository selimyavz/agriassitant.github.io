"""FAZ 4: Human-in-the-Loop (HITL) Onay Mekanizması.

Deterministik hesaplayıcının ürettiği sulama ve gübreleme önerilerini otomatik uygulamadan önce
kullanıcı onayına sunar:
  * Onayla      (`approved`) : önerilen doz olduğu gibi kabul edilir.
  * Reddet      (`rejected`) : eylem iptal edilir, uygulanmaz.
  * Doz Düzenle (`modified`) : kullanıcının girdiği yeni doz/ürün miktarlarıyla güncellenir.
  * Beklemede   (`pending`)  : etkileşimsiz (asenkron UI/kuyruk) modda karar beklenir; sonradan
                               `resolve()` ile karara bağlanabilir.

Tüm kararlar, düzenlenen dozlar ve karar gerekçesi `data/logger.py` (`approval_logs` ve
`decision_logs`) üzerinden SQLite'a kalıcı olarak kaydedilir.
"""
from __future__ import annotations

from datetime import datetime
from typing import Any, Callable, Dict, List, Literal, Optional, Tuple

from pydantic import BaseModel, ConfigDict, Field, model_validator

from data.logger import LogStore
from tools import calculator as calc
from workflow.cooldown import ActionType, SensorSnapshot

DecisionStatus = Literal["pending", "approved", "rejected", "modified"]


class UserDecision(BaseModel):
    """Kullanıcının bir öneri için verdiği karar."""
    model_config = ConfigDict(extra="forbid")

    status: DecisionStatus
    modified_amount: Optional[float] = Field(default=None, ge=0)
    modified_nutrients_kg_da: Optional[Dict[str, float]] = None
    modified_products_kg_da: Optional[Dict[str, float]] = None
    reason: str = ""

    @model_validator(mode="after")
    def _validate_modified(self) -> "UserDecision":
        if self.status == "modified":
            has_override = (
                self.modified_amount is not None
                or bool(self.modified_nutrients_kg_da)
                or bool(self.modified_products_kg_da)
            )
            if not has_override:
                raise ValueError(
                    "Doz düzenleme ('modified') kararı için yeni doz (modified_amount, "
                    "modified_nutrients_kg_da veya modified_products_kg_da) verilmelidir."
                )
            for dct_name, dct in (
                ("modified_nutrients_kg_da", self.modified_nutrients_kg_da),
                ("modified_products_kg_da", self.modified_products_kg_da),
            ):
                if dct is not None and any(v < 0 for v in dct.values()):
                    raise ValueError(f"{dct_name} negatif değer içeremez")
        return self


class ApprovalProposal(BaseModel):
    """Kullanıcı onayına sunulan eylem önerisi."""
    approval_id: Optional[int] = None
    created_ts: datetime
    crop: str
    stage: str
    action_type: ActionType
    proposed_amount: float = Field(ge=0)
    unit: str
    proposed_details: Dict[str, Any] = Field(default_factory=dict)
    system_reason: str = ""
    sensor_snapshot: SensorSnapshot


class ApprovalRecord(BaseModel):
    """Onay sürecinin kalıcı/raporlanabilir kaydı."""
    approval_id: Optional[int] = None
    created_ts: datetime
    decided_ts: Optional[datetime] = None
    crop: str
    stage: str
    action_type: ActionType
    status: DecisionStatus
    proposed_amount: float = Field(ge=0)
    final_amount: Optional[float] = None
    unit: str
    proposed_details: Dict[str, Any] = Field(default_factory=dict)
    final_details: Optional[Dict[str, Any]] = None
    system_reason: str = ""
    user_reason: str = ""
    sensor_snapshot: SensorSnapshot

    @property
    def is_executable(self) -> bool:
        return self.status in ("approved", "modified") and (self.final_amount or 0.0) > 0.0

    @property
    def effective_amount(self) -> float:
        if self.final_amount is not None:
            return self.final_amount
        return self.proposed_amount if self.status == "approved" else 0.0

    @property
    def effective_details(self) -> Dict[str, Any]:
        return self.final_details if self.final_details is not None else self.proposed_details


ApprovalHandler = Callable[[ApprovalProposal], UserDecision]

_DECISION_LOG_ACTIONS: Dict[Tuple[str, str], str] = {
    ("sulama", "pending"): "sulama_onay_bekliyor",
    ("sulama", "approved"): "sulama_onaylandi",
    ("sulama", "rejected"): "sulama_reddedildi",
    ("sulama", "modified"): "sulama_duzenlendi",
    ("gubreleme", "pending"): "gubreleme_onay_bekliyor",
    ("gubreleme", "approved"): "gubreleme_onaylandi",
    ("gubreleme", "rejected"): "gubreleme_reddedildi",
    ("gubreleme", "modified"): "gubreleme_duzenlendi",
}


def compute_final_dose(
    proposal: ApprovalProposal, decision: UserDecision
) -> Tuple[Optional[float], Optional[Dict[str, Any]]]:
    """Karara göre nihai miktar ve detay sözlüğünü deterministik olarak hesaplar."""
    if decision.status == "pending":
        return None, None
    if decision.status == "rejected":
        return 0.0, None
    if decision.status == "approved":
        return proposal.proposed_amount, dict(proposal.proposed_details)

    # status == "modified"
    if proposal.action_type == "sulama":
        if decision.modified_amount is None or decision.modified_amount <= 0:
            raise ValueError("Düzenlenen sulama dozu (modified_amount) > 0 olmalıdır; iptal için 'rejected' seçin.")
        gross = round(float(decision.modified_amount), 2)
        eff = float(proposal.proposed_details.get("efficiency", 0.90))
        area = float(proposal.proposed_details.get("area_da", 1.0))
        net = round(gross * eff, 2)
        details = {
            **proposal.proposed_details,
            "gross_mm": gross,
            "net_mm": net,
            "volume_m3_per_da": gross,
            "total_volume_m3": round(gross * area, 2),
        }
        return gross, details

    # action_type == "gubreleme"
    area = float(proposal.proposed_details.get("area_da", 1.0))
    splits = max(1, int(proposal.proposed_details.get("splits", 1)))

    if decision.modified_products_kg_da is not None:
        prods = {k: round(float(v), 2) for k, v in decision.modified_products_kg_da.items() if v > 0}
        if decision.modified_nutrients_kg_da is not None:
            nuts = {
                "N": round(float(decision.modified_nutrients_kg_da.get("N", 0.0)), 2),
                "P2O5": round(float(decision.modified_nutrients_kg_da.get("P2O5", 0.0)), 2),
                "K2O": round(float(decision.modified_nutrients_kg_da.get("K2O", 0.0)), 2),
            }
        else:
            n_sum = p_sum = k_sum = 0.0
            for pname, kg in prods.items():
                if pname in calc.FERTILIZERS:
                    rn, rp, rk = calc.FERTILIZERS[pname]
                    n_sum += kg * rn
                    p_sum += kg * rp
                    k_sum += kg * rk
            nuts = {"N": round(n_sum, 2), "P2O5": round(p_sum, 2), "K2O": round(k_sum, 2)}
        total_amt = round(sum(prods.values()), 2)
    elif decision.modified_nutrients_kg_da is not None:
        n_need = float(decision.modified_nutrients_kg_da.get("N", 0.0))
        p_need = float(decision.modified_nutrients_kg_da.get("P2O5", 0.0))
        k_need = float(decision.modified_nutrients_kg_da.get("K2O", 0.0))
        prods_raw: Dict[str, float] = {}
        n_sup = 0.0
        if p_need > 0:
            dap = p_need / calc.FERTILIZERS["DAP (18-46-0)"][1]
            prods_raw["DAP (18-46-0)"] = dap
            n_sup = dap * calc.FERTILIZERS["DAP (18-46-0)"][0]
        if k_need > 0:
            prods_raw["Potasyum Sülfat (0-0-50)"] = k_need / calc.FERTILIZERS["Potasyum Sülfat (0-0-50)"][2]
        n_rest = n_need - n_sup
        if n_rest > 0:
            n_src = calc.nitrogen_source_for_ph(proposal.crop, proposal.sensor_snapshot.ph)
            prods_raw[n_src] = n_rest / calc.FERTILIZERS[n_src][0]
        prods = {k: round(v, 2) for k, v in prods_raw.items() if round(v, 2) > 0}
        nuts = {"N": round(max(n_need, n_sup), 2), "P2O5": round(p_need, 2), "K2O": round(k_need, 2)}
        total_amt = round(sum(prods.values()), 2)
    else:
        assert decision.modified_amount is not None
        if decision.modified_amount <= 0:
            raise ValueError("Düzenlenen gübre dozu (modified_amount) > 0 olmalıdır; iptal için 'rejected' seçin.")
        total_amt = round(float(decision.modified_amount), 2)
        ratio = (total_amt / proposal.proposed_amount) if proposal.proposed_amount > 0 else 1.0
        base_prods = proposal.proposed_details.get("products_kg_da", {})
        base_nuts = proposal.proposed_details.get("nutrients_kg_da", {})
        prods = {k: round(float(v) * ratio, 2) for k, v in base_prods.items() if round(float(v) * ratio, 2) > 0}
        nuts = {k: round(float(v) * ratio, 2) for k, v in base_nuts.items()}

    if total_amt <= 0:
        raise ValueError("Düzenlenen gübre dozu > 0 olmalıdır; iptal için 'rejected' seçin.")

    details = {
        **proposal.proposed_details,
        "nutrients_kg_da": nuts,
        "products_kg_da": prods,
        "products_total_kg": {k: round(v * area, 2) for k, v in prods.items()},
        "per_application_kg_da": {k: round(v / splits, 2) for k, v in prods.items()},
    }
    return total_amt, details


class CLIApprovalHandler:
    """Komut satırı üzerinden etkileşimli onay yöneticisi (test için input/output enjekte edilebilir)."""

    def __init__(
        self,
        input_fn: Callable[[str], str] = input,
        output_fn: Callable[[str], None] = print,
    ):
        self.input_fn = input_fn
        self.output_fn = output_fn

    def __call__(self, proposal: ApprovalProposal) -> UserDecision:
        self.output_fn(
            f"\n[HITL ONAY] {proposal.crop.upper()} ({proposal.stage}) - {proposal.action_type.upper()}: "
            f"{proposal.proposed_amount:g} {proposal.unit}\n"
            f"  Sistem gerekçesi: {proposal.system_reason}"
        )
        choice = self.input_fn("Kararınız ([O]nayla / [R]eddet / [D]oz düzenle / [B]eklet): ").strip().lower()
        if choice in ("o", "onayla", "approve", "approved", "e", "evet", "y"):
            reason = self.input_fn("Gerekçe (isteğe bağlı): ").strip()
            return UserDecision(status="approved", reason=reason or "Kullanıcı tarafından onaylandı.")
        if choice in ("r", "reddet", "reject", "rejected", "h", "hayir"):
            reason = self.input_fn("Red gerekçesi: ").strip()
            return UserDecision(status="rejected", reason=reason or "Kullanıcı tarafından reddedildi.")
        if choice in ("d", "duzenle", "düzenle", "modify", "modified"):
            raw_amt = self.input_fn(f"Yeni miktar ({proposal.unit}): ").strip()
            amt = float(raw_amt)
            reason = self.input_fn("Düzenleme gerekçesi: ").strip()
            return UserDecision(
                status="modified",
                modified_amount=amt,
                reason=reason or f"Kullanıcı dozu {amt:g} {proposal.unit} olarak düzenledi.",
            )
        return UserDecision(status="pending", reason="Kullanıcı kararını erteledi (onay bekliyor).")


class HITLManager:
    """Önerileri oluşturur, kullanıcı kararlarını işler ve SQLite (`LogStore`) ile senkronize tutar."""

    def __init__(self, log_store: Optional[LogStore] = None, handler: Optional[ApprovalHandler] = None):
        self.log_store = log_store
        self.handler = handler
        self._records: Dict[int, ApprovalRecord] = {}
        self._next_mem_id = 1

    def submit(
        self,
        proposal: ApprovalProposal,
        handler: Optional[ApprovalHandler] = None,
        decided_ts: Optional[datetime] = None,
    ) -> ApprovalRecord:
        active_handler = handler if handler is not None else self.handler
        if active_handler is None:
            existing = next(
                (r for r in self.pending(crop=proposal.crop) if r.action_type == proposal.action_type),
                None,
            )
            if existing is not None:
                if existing.approval_id is not None:
                    self._records[existing.approval_id] = existing
                return existing

        if self.log_store is not None:
            app_id = self.log_store.log_approval_request(
                crop=proposal.crop,
                stage=proposal.stage,
                action_type=proposal.action_type,
                proposed_amount=proposal.proposed_amount,
                unit=proposal.unit,
                status="pending",
                proposed_details=proposal.proposed_details,
                system_reason=proposal.system_reason,
                sensor_snapshot=proposal.sensor_snapshot.model_dump(),
                created_ts=proposal.created_ts,
            )
        else:
            app_id = self._next_mem_id
            self._next_mem_id += 1

        proposal_with_id = proposal.model_copy(update={"approval_id": app_id})
        record = ApprovalRecord(
            approval_id=app_id,
            created_ts=proposal.created_ts,
            crop=proposal.crop,
            stage=proposal.stage,
            action_type=proposal.action_type,
            status="pending",
            proposed_amount=proposal.proposed_amount,
            unit=proposal.unit,
            proposed_details=dict(proposal.proposed_details),
            system_reason=proposal.system_reason,
            sensor_snapshot=proposal.sensor_snapshot,
        )
        self._records[app_id] = record

        if active_handler is not None:
            decision = active_handler(proposal_with_id)
            if decision.status != "pending":
                return self.resolve(app_id, decision, decided_ts=decided_ts or proposal.created_ts)
            if decision.reason:
                record = record.model_copy(update={"user_reason": decision.reason})
                self._records[app_id] = record

        self._write_decision_log(record)
        return record

    def resolve(
        self,
        approval_id: int,
        decision: UserDecision,
        decided_ts: Optional[datetime] = None,
    ) -> ApprovalRecord:
        record = self.get(approval_id)
        if record is None:
            raise KeyError(f"Onay kaydı bulunamadı: id={approval_id}")
        if record.status != "pending":
            raise ValueError(
                f"Onay kaydı (id={approval_id}) zaten karara bağlanmış ('{record.status}'); tekrar değiştirilemez."
            )

        proposal = ApprovalProposal(
            approval_id=record.approval_id,
            created_ts=record.created_ts,
            crop=record.crop,
            stage=record.stage,
            action_type=record.action_type,
            proposed_amount=record.proposed_amount,
            unit=record.unit,
            proposed_details=record.proposed_details,
            system_reason=record.system_reason,
            sensor_snapshot=record.sensor_snapshot,
        )
        final_amt, final_details = compute_final_dose(proposal, decision)
        when = decided_ts or datetime.now()

        if self.log_store is not None and decision.status != "pending":
            self.log_store.update_approval_decision(
                approval_id=approval_id,
                status=decision.status,
                final_amount=final_amt,
                final_details=final_details,
                user_reason=decision.reason,
                decided_ts=when,
            )

        updated = record.model_copy(
            update={
                "status": decision.status,
                "decided_ts": when if decision.status != "pending" else None,
                "final_amount": final_amt,
                "final_details": final_details,
                "user_reason": decision.reason,
            }
        )
        self._records[approval_id] = updated
        self._write_decision_log(updated)
        return updated

    def get(self, approval_id: int) -> Optional[ApprovalRecord]:
        if approval_id in self._records:
            return self._records[approval_id]
        if self.log_store is not None:
            row = self.log_store.get_approval(approval_id)
            if row is not None:
                rec = self._row_to_record(row)
                self._records[approval_id] = rec
                return rec
        return None

    def pending(self, crop: Optional[str] = None) -> List[ApprovalRecord]:
        if self.log_store is not None:
            return [self._row_to_record(r) for r in self.log_store.recent_approvals(limit=100, crop=crop, status="pending")]
        out = [r for r in self._records.values() if r.status == "pending" and (crop is None or r.crop == crop)]
        return sorted(out, key=lambda x: x.approval_id or 0, reverse=True)

    def _write_decision_log(self, rec: ApprovalRecord) -> None:
        if self.log_store is None:
            return
        action_name = _DECISION_LOG_ACTIONS[(rec.action_type, rec.status)]
        amt = rec.final_amount if rec.final_amount is not None else rec.proposed_amount
        reason = rec.user_reason or rec.system_reason
        self.log_store.log_decision(
            action=action_name,
            crop=rec.crop,
            stage=rec.stage,
            amount=amt,
            unit=rec.unit,
            reasoning=reason,
            context={
                "approval_id": rec.approval_id,
                "decision": rec.status,
                "proposed_amount": rec.proposed_amount,
                "final_amount": rec.final_amount,
                "user_reason": rec.user_reason,
                "system_reason": rec.system_reason,
                "proposed_details": rec.proposed_details,
                "final_details": rec.final_details,
            },
            ts=rec.decided_ts or rec.created_ts,
        )

    @staticmethod
    def _row_to_record(row: Dict[str, Any]) -> ApprovalRecord:
        snap_raw = row.get("sensor_snapshot") or {}
        snap = SensorSnapshot(
            moisture_pct=snap_raw.get("moisture_pct", 0.0),
            n_ppm=snap_raw.get("n_ppm", 0.0),
            p_ppm=snap_raw.get("p_ppm", 0.0),
            k_ppm=snap_raw.get("k_ppm", 0.0),
            ec_ds_m=snap_raw.get("ec_ds_m", 0.0),
            ph=snap_raw.get("ph", 7.0),
        )
        return ApprovalRecord(
            approval_id=row["id"],
            created_ts=datetime.fromisoformat(row["created_ts"]),
            decided_ts=datetime.fromisoformat(row["decided_ts"]) if row.get("decided_ts") else None,
            crop=row["crop"],
            stage=row.get("stage") or "",
            action_type=row["action_type"],
            status=row["status"],
            proposed_amount=float(row["proposed_amount"]),
            final_amount=float(row["final_amount"]) if row.get("final_amount") is not None else None,
            unit=row["unit"],
            proposed_details=row.get("proposed_details") or {},
            final_details=row.get("final_details"),
            system_reason=row.get("system_reason") or "",
            user_reason=row.get("user_reason") or "",
            sensor_snapshot=snap,
        )
