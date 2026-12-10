"""RAG Ajanı: durum (iklim + sensör) -> hedefli sorgular -> vektör tarama -> kaynaklı öneriler.

Kural tabanlı mod: her konu için `AgriVectorStore.answer()` ile çıkarımsal cümleler seçilir.
LLM modu: tüm kanıtlar numaralı bağlam olarak verilir; LLM'in ürettiği her madde geçerli bir
kaynağa atıf yapmak zorundadır (atıfsız/uydurma atıflı maddeler elenir = grounding guardrail).
"""
from __future__ import annotations

import dataclasses
import re
from typing import Any, Dict, List, Optional, Tuple

from agents.base import COMMON_RULES, BaseAgent
from agents.schemas import (AgronomicGuidance, ClimateAssessment, GuidanceNarrative, GuidancePoint,
                            SensorAssessment)
from data.crops import get_crop

NUTRIENT_WORDS = {"N": "azot", "P": "fosfor", "K": "potasyum"}
RISK_QUERIES = {
    "HEAT_STRESS": "yüksek sıcaklık stresi sulama",
    "FROST": "don ve düşük sıcaklık",
    "LOW_TEMP_POLLINATION": "düşük gece sıcaklığı çiçeklenme tozlaşma",
    "HEAVY_RAIN": "aşırı yağış azot yıkanması drenaj",
    "HIGH_WIND": "rüzgar yağmurlama sulama",
    "HIGH_ET": "yüksek buharlaşma su ihtiyacı",
}
MAX_RISK_QUERIES = 2


class RAGAgent(BaseAgent[AgronomicGuidance]):
    name = "rag_ajani"
    system_prompt = COMMON_RULES + (
        " Görevin: YALNIZCA verilen numaralı kaynak parçalarına dayanarak sulama, gübreleme ve iklim "
        "riskleri hakkında kısa öneriler üretmek. Her maddenin 'citations' alanına dayandığın kaynak "
        "numaralarını yaz. Kaynaklarda olmayan bilgi ekleme; sayısal doz verme.")

    def __init__(self, vector_store: Optional[Any] = None, llm: Optional[Any] = None, k: int = 3):
        super().__init__(llm)
        self.store = vector_store
        self.k = k

    # ---- sorgu planlama ----
    def build_queries(self, crop: str, stage: str, climate: Optional[ClimateAssessment],
                      sensor: Optional[SensorAssessment]) -> List[Tuple[str, str]]:
        c = get_crop(crop)
        s = c.stage(stage)
        base = f"{c.name} {s.name}"
        irr = f"{base} döneminde sulama ve toprak nemi"
        if sensor and sensor.water_status in ("kritik", "dusuk"):
            irr += " su stresi"
        fert = f"{base} gübreleme"
        if sensor:
            fert += "".join(f" {NUTRIENT_WORDS[x]}" for x in sensor.low_parameters() if x in NUTRIENT_WORDS)
            if "EC" in sensor.high_parameters():
                fert += " tuzluluk EC yıkama"
            if any(p.name == "pH" and p.status != "normal" for p in sensor.parameters):
                fert += " pH"
        queries = [("sulama", irr), ("gubreleme", fert)]
        if climate:
            for code in [r.code for r in climate.risks if r.code in RISK_QUERIES][:MAX_RISK_QUERIES]:
                queries.append(("risk", f"{c.name} {RISK_QUERIES[code]}"))
        return queries

    # ---- deterministik kısım ----
    def retrieve(self, crop: str, stage: str, climate: Optional[ClimateAssessment] = None,
                 sensor: Optional[SensorAssessment] = None) -> Tuple[AgronomicGuidance, List[Any]]:
        """(kural tabanlı rehberlik, global numaralı kanıt listesi)"""
        queries = self.build_queries(crop, stage, climate, sensor)
        qtexts = [q for _, q in queries]
        if self.store is None:
            return AgronomicGuidance(queries=qtexts, summary="Bilgi tabanı kullanılamıyor.",
                                     notes=["Vektör deposu yok; kaynaklı öneri üretilemedi."]), []

        global_ids: Dict[str, int] = {}
        evidences: List[Any] = []
        points: List[GuidancePoint] = []
        notes: List[str] = []
        for topic, q in queries:
            ans = self.store.answer(q, crop=crop, k=self.k, max_sentences=2)
            if not ans.response.has_evidence:
                notes.append(f"'{q}' için kanıt bulunamadı.")
                continue
            local_to_global: Dict[int, int] = {}
            for e in ans.response.evidences:
                if e.chunk_id not in global_ids:
                    global_ids[e.chunk_id] = len(evidences) + 1
                    evidences.append(dataclasses.replace(e, ref=global_ids[e.chunk_id]))
                local_to_global[e.ref] = global_ids[e.chunk_id]
            text = re.sub(r"\[(\d+)\]", lambda m: f"[{local_to_global.get(int(m.group(1)), m.group(1))}]", ans.text)
            cites = sorted({local_to_global[int(x)] for x in re.findall(r"\[(\d+)\]", ans.text)
                            if int(x) in local_to_global})
            points.append(GuidancePoint(topic=topic, text=text, citations=cites))

        summary = (f"{len(queries)} sorgu ile {len(evidences)} kaynak parçası bulundu; "
                   f"{len(points)} kaynaklı öneri üretildi.") if evidences else "İlgili kaynak bulunamadı."
        guidance = AgronomicGuidance(queries=qtexts, points=points, sources=[e.citation for e in evidences],
                                     summary=summary, notes=notes)
        return guidance, evidences

    # ---- LLM zenginleştirme ----
    @staticmethod
    def _merge(base: AgronomicGuidance, n: GuidanceNarrative) -> AgronomicGuidance:
        valid_refs = set(range(1, len(base.sources) + 1))
        points: List[GuidancePoint] = []
        dropped = 0
        for p in n.points:
            cites = sorted({c for c in p.citations if c in valid_refs})
            if not cites or not p.text.strip():
                dropped += 1
                continue
            points.append(p.model_copy(update={"citations": cites}))
        if not points:
            raise ValueError("LLM kaynaklı (geçerli atıflı) öneri üretmedi")
        notes = list(base.notes)
        if dropped:
            notes.append(f"Geçerli kaynağa atıf yapmayan {dropped} LLM önerisi elendi.")
        return base.model_copy(update={"points": points, "summary": n.summary.strip() or base.summary,
                                       "notes": notes})

    def run(self, crop: str, stage: str, climate: Optional[ClimateAssessment] = None,
            sensor: Optional[SensorAssessment] = None) -> AgronomicGuidance:
        base, evidences = self.retrieve(crop, stage, climate, sensor)
        if not evidences:
            return base  # kanıt yoksa LLM'e gitmeye gerek yok (halüsinasyon riski)
        context = "\n\n".join(f"[{e.ref}] ({e.source} › {e.section})\n{e.text.strip()}" for e in evidences)
        payload = {
            "urun": crop, "evre": stage,
            "iklim_ozeti": climate.summary if climate else None,
            "iklim_riskleri": [r.message for r in climate.risks] if climate else [],
            "sensor_ozeti": sensor.summary if sensor else None,
            "kaynaklar": context,
            "kural_tabanli_oneriler": [p.model_dump() for p in base.points],
        }
        return self._enrich(base, GuidanceNarrative, payload, self._merge)
