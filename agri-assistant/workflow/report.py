"""Günlük rapor şeması ve Markdown çıktısı (FAZ 3 + FAZ 4 Cooldown/HITL)."""
from __future__ import annotations

from datetime import date
from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, Field

from agents.schemas import AgronomicGuidance, ClimateAssessment, SensorAssessment
from workflow.cooldown import CooldownEvaluation
from workflow.hitl import ApprovalRecord

StepName = Literal["veri_getirme", "vektor_tarama", "doz_hesaplama", "onay_ve_hafiza", "gunluk_rapor"]
STEP_ORDER: List[str] = ["veri_getirme", "vektor_tarama", "doz_hesaplama", "onay_ve_hafiza", "gunluk_rapor"]
STEP_TITLES = {
    "veri_getirme": "Veri Getirme",
    "vektor_tarama": "Vektör Tarama",
    "doz_hesaplama": "Doz Hesaplama",
    "onay_ve_hafiza": "Cooldown ve HITL Onay",
    "gunluk_rapor": "Günlük Rapor",
}

ActionApprovalStatus = Literal["auto", "pending", "approved", "rejected", "modified", "suppressed", "postponed"]


class StepRecord(BaseModel):
    name: StepName
    status: Literal["ok", "fallback", "error", "skipped"]
    duration_ms: float = Field(ge=0)
    detail: str = ""


class ActionItem(BaseModel):
    kind: Literal["sulama", "gubreleme", "uyari", "bilgi"]
    title: str
    amount: Optional[float] = None
    unit: Optional[str] = None
    timing: Optional[str] = None
    reason: str = ""
    citations: List[int] = Field(default_factory=list)
    approval_id: Optional[int] = None
    approval_status: Optional[ActionApprovalStatus] = None


class DailyReport(BaseModel):
    report_date: date
    crop: str
    crop_name: str
    stage: str
    stage_name: str
    days_since_sowing: Optional[int] = None
    area_da: float
    climate: Optional[ClimateAssessment] = None
    sensor: Optional[SensorAssessment] = None
    guidance: Optional[AgronomicGuidance] = None
    irrigation: Optional[Dict[str, Any]] = None       # tools.calculator.IrrigationPlan (deterministik)
    fertilization: Optional[Dict[str, Any]] = None    # tools.calculator.FertilizerPlan (deterministik)
    approvals: List[ApprovalRecord] = Field(default_factory=list)
    cooldowns: List[CooldownEvaluation] = Field(default_factory=list)
    hitl_enabled: bool = False
    actions: List[ActionItem] = Field(default_factory=list)
    warnings: List[str] = Field(default_factory=list)
    steps: List[StepRecord] = Field(default_factory=list)
    llm_used: bool = False

    def step(self, name: str) -> Optional[StepRecord]:
        return next((s for s in self.steps if s.name == name), None)

    def approval_for(self, action_type: str) -> Optional[ApprovalRecord]:
        return next((a for a in self.approvals if a.action_type == action_type), None)

    def cooldown_for(self, action_type: str) -> Optional[CooldownEvaluation]:
        return next((c for c in self.cooldowns if c.action_type == action_type), None)

    def pending_approvals(self) -> List[ApprovalRecord]:
        return [a for a in self.approvals if a.status == "pending"]

    def to_markdown(self) -> str:
        return render_markdown(self)


def _cite(refs: List[int]) -> str:
    return " " + "".join(f"[{r}]" for r in refs) if refs else ""


def render_markdown(r: DailyReport) -> str:
    L: List[str] = []
    L.append(f"# Günlük Sulama ve Gübreleme Raporu - {r.report_date.isoformat()}")
    day = f", ekimden {r.days_since_sowing}. gün" if r.days_since_sowing is not None else ""
    hitl_lbl = " | **HITL:** açık" if r.hitl_enabled else ""
    L.append(f"**Ürün:** {r.crop_name} | **Evre:** {r.stage_name}{day} | **Alan:** {r.area_da:g} da | "
             f"**Mod:** {'LLM + kural' if r.llm_used else 'kural tabanlı'}{hitl_lbl}\n")

    L.append("## Yapılacaklar")
    if r.actions:
        for a in r.actions:
            amt = f" - **{a.amount:g} {a.unit}**" if a.amount is not None else ""
            tm = f" _(Zaman: {a.timing})_" if a.timing else ""
            L.append(f"- **{a.title}**{amt}{tm}{_cite(a.citations)}")
            if a.reason:
                L.append(f"  - {a.reason}")
    else:
        L.append("- Bugün için işlem önerilmiyor.")

    if r.warnings:
        L.append("\n## Uyarılar")
        L.extend(f"- {w}" for w in r.warnings)

    if r.cooldowns or r.approvals:
        L.append("\n## Cooldown ve HITL Onay Durumu")
        for cd in r.cooldowns:
            L.append(f"- **Cooldown ({cd.action_type})** [{cd.status}]: {cd.reason}")
        for ap in r.approvals:
            final_str = f" -> nihai: {ap.final_amount:g} {ap.unit}" if ap.final_amount is not None else ""
            reason_str = f" ({ap.user_reason})" if ap.user_reason else ""
            L.append(
                f"- **Onay #{ap.approval_id} ({ap.action_type})** [{ap.status}]: "
                f"önerilen {ap.proposed_amount:g} {ap.unit}{final_str}{reason_str}"
            )

    if r.climate:
        c = r.climate
        L.append("\n## İklim Değerlendirmesi")
        L.append(c.summary)
        L.append(f"\n| Tmin/Tmax | Nem | Rüzgar (2 m) | Yağış (24 sa) | ET0 | Kaynak |\n|---|---|---|---|---|---|\n"
                 f"| {c.temp_min_c}/{c.temp_max_c} °C | %{c.humidity_mean} | {c.wind_2m_ms} m/s | "
                 f"{c.rain_forecast_mm} mm | {c.et0_mm} mm/gün | {c.data_source}{' (yedek)' if c.is_fallback_data else ''} |")

    if r.sensor:
        s = r.sensor
        L.append("\n## Toprak Sensörü Analizi")
        L.append(s.summary)
        L.append("\n| Parametre | Değer | Hedef | Durum |\n|---|---|---|---|")
        L.append(f"| Nem | %{s.moisture_pct} | - | {s.water_status} |")
        for p in s.parameters:
            L.append(f"| {p.name} | {p.value} {p.unit} | {p.target} | {p.status} |")
        L.append(f"\nVeri kalitesi: {s.data_quality} ({s.reading_count} okuma)")

    if r.irrigation or r.fertilization:
        L.append("\n## Hesaplama Detayı (FAO-56)")
        if r.irrigation:
            i = r.irrigation
            L.append(f"- ETc: {i['etc_mm']} mm, TAW: {i['taw_mm']} mm, RAW: {i['raw_mm']} mm, "
                     f"tahmini tükenme: {i['depletion_mm']} mm")
            L.append(f"- Net: {i['net_mm']} mm, brüt: {i['gross_mm']} mm, toplam hacim: {i['total_volume_m3']} m³")
        if r.fertilization:
            f = r.fertilization
            nut = ", ".join(f"{k} {v} kg/da" for k, v in f["nutrients_kg_da"].items())
            L.append(f"- Saf besin ihtiyacı: {nut}")
            if f["products_kg_da"]:
                L.append("- Ticari gübre: " + ", ".join(f"{k}: {v} kg/da" for k, v in f["products_kg_da"].items()))

    if r.guidance and (r.guidance.points or r.guidance.sources):
        g = r.guidance
        L.append("\n## Kaynaklı Zirai Öneriler")
        if g.summary:
            L.append(g.summary + "\n")
        for p in g.points:
            L.append(f"- _{p.topic}_: {p.text}{'' if '[' in p.text else _cite(p.citations)}")
        if g.sources:
            L.append("\n### Kaynaklar")
            L.extend(f"- {src}" for src in g.sources)

    L.append("\n## İş Akışı")
    L.append("| Adım | Durum | Süre (ms) | Detay |\n|---|---|---|---|")
    for st in r.steps:
        L.append(f"| {STEP_TITLES[st.name]} | {st.status} | {st.duration_ms:.0f} | {st.detail} |")
    return "\n".join(L) + "\n"
