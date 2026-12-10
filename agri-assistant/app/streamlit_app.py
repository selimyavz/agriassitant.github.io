"""FAZ 5: Agent ve RAG Tabanlı Otonom Gübreleme ve Sulama Asistanı - Streamlit Arayüzü.

Çalıştırma (proje kök dizininden):
    streamlit run app/streamlit_app.py
"""
from __future__ import annotations

import csv
import html
import io
import json
import sys
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import streamlit as st

from app.controller import WEATHER_SCENARIOS, DashboardController
from data.crops import CROPS, get_crop
from workflow.benchmark import SCENARIO_PRESETS, FixedScheduleConfig
from workflow.cooldown import CooldownConfig
from workflow.pipeline import AUTO
from workflow.report import STEP_TITLES, StepRecord

PROFILE_LABELS = {
    "degisken": "Değişken Yaz (Sıcak Hava Dalgası + Sağanak Yağış)",
    "kurak": "Kurak ve Sıcak Dönem",
    "yagisli": "Yağışlı ve Serin Dönem",
}

STATUS_BADGES = {
    "ok": ("#dcfce7", "#166534", "OK"),
    "fallback": ("#fef9c3", "#854d0e", "YEDEK"),
    "skipped": ("#f3f4f6", "#4b5563", "ATLANDI"),
    "error": ("#fee2e2", "#991b1b", "HATA"),
}


def render_step_card_html(st_rec: StepRecord) -> str:
    bg, fg, lbl = STATUS_BADGES.get(st_rec.status, ("#f3f4f6", "#374151", st_rec.status))
    safe_bg = html.escape(str(bg), quote=True)
    safe_fg = html.escape(str(fg), quote=True)
    safe_title = html.escape(str(STEP_TITLES.get(st_rec.name, st_rec.name)), quote=True)
    safe_lbl = html.escape(str(lbl), quote=True)
    safe_detail = html.escape(str(st_rec.detail), quote=True)
    return (
        f'<div style="background:{safe_bg};color:{safe_fg};padding:10px 12px;border-radius:8px;'
        f'border:1px solid {safe_fg}33;min-height:95px">'
        f'<div style="font-weight:700;font-size:13px">{safe_title}</div>'
        f'<div style="font-size:11px;margin:4px 0"><b>[{safe_lbl}]</b> • {st_rec.duration_ms:.0f} ms</div>'
        f'<div style="font-size:11px;opacity:0.9">{safe_detail}</div>'
        f'</div>'
    )


def _get_controller() -> DashboardController:
    if "agri_ctrl" not in st.session_state:
        reports_dir = ROOT / "reports"
        ctrl = DashboardController(reports_dir=reports_dir, llm=AUTO)
        has_history = bool(
            ctrl.log_store.recent_approvals(limit=1) or ctrl.log_store.recent_decisions(limit=1)
        )
        if not has_history:
            # İlk açılışta hazır görünüm için bir günlük analiz üret
            ctrl.run_analysis(weather_mode="simulation", weather_scenario="sicak_dalga")
        if ctrl.last_benchmark is None:
            ctrl.run_schedule_comparison(days=21, climate_profile="degisken")
        st.session_state["agri_ctrl"] = ctrl
    return st.session_state["agri_ctrl"]


def _rows_to_csv(rows: List[Dict[str, Any]]) -> str:
    if not rows:
        return ""
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=list(rows[0].keys()))
    writer.writeheader()
    writer.writerows(rows)
    return buf.getvalue()


def main() -> None:
    st.set_page_config(
        page_title="Otonom Gübreleme ve Sulama Asistanı",
        page_icon="🌱",
        layout="wide",
    )

    ctrl = _get_controller()

    # ------------------------------------------------------------------
    # SOL KENAR ÇUBUĞU (Kontrol Paneli)
    # ------------------------------------------------------------------
    with st.sidebar:
        st.title("🌱 Kontrol Paneli")
        st.caption(f"Simülasyon Zamanı: **{ctrl.current_time.strftime('%Y-%m-%d %H:%M')}**")

        st.subheader("1. Ürün ve Tarla")
        crop_keys = list(CROPS.keys())
        crop_labels = {k: CROPS[k].name for k in crop_keys}
        sel_crop = st.selectbox(
            "Ürün Seçimi",
            options=crop_keys,
            index=crop_keys.index(ctrl.config.crop),
            format_func=lambda k: crop_labels[k],
        )
        crop_obj = get_crop(sel_crop)

        stage_mode = st.radio(
            "Gelişim Evresi Belirleme",
            options=["days", "manual"],
            format_func=lambda m: "Ekimden Geçen Gün ile" if m == "days" else "Manuel Evre Seçimi",
            horizontal=True,
        )

        if stage_mode == "days":
            default_day = ctrl.config.days_since_sowing if ctrl.config.days_since_sowing is not None else 70
            sel_days = int(
                st.slider(
                    "Ekimden Geçen Gün",
                    min_value=0,
                    max_value=int(crop_obj.total_days + 15),
                    value=min(int(default_day), int(crop_obj.total_days + 15)),
                )
            )
            inferred_stage = crop_obj.stage_for_day(sel_days)
            st.info(f"Hesaplanan Evre: **{inferred_stage.name}** (`Kc = {inferred_stage.kc}`)")
            sel_stage = None
        else:
            stage_keys = [s.key for s in crop_obj.stages]
            stage_names = {s.key: f"{s.name} (Kc={s.kc})" for s in crop_obj.stages}
            cur_stage_key = ctrl.config.stage_obj.key if ctrl.config.crop == sel_crop else "ciceklenme"
            sel_stage = st.selectbox(
                "Fenolojik Evre",
                options=stage_keys,
                index=stage_keys.index(cur_stage_key),
                format_func=lambda k: stage_names[k],
            )
            sel_days = None

        col_a, col_b = st.columns(2)
        with col_a:
            area_da = float(st.number_input("Tarla Alanı (da)", min_value=0.5, max_value=1000.0, value=float(ctrl.config.area_da), step=0.5))
        with col_b:
            splits = int(st.number_input("Gübre Bölme", min_value=1, max_value=6, value=int(ctrl.config.fertilizer_splits), step=1))

        irr_sys = st.selectbox(
            "Sulama Sistemi Randımanı",
            options=[0.90, 0.75, 0.60],
            index=[0.90, 0.75, 0.60].index(ctrl.config.irrigation_efficiency)
            if ctrl.config.irrigation_efficiency in (0.90, 0.75, 0.60)
            else 0,
            format_func=lambda v: "Damla Sulama (%90)" if v == 0.90 else ("Yağmurlama (%75)" if v == 0.75 else "Salma / Karık (%60)"),
        )

        st.divider()
        st.subheader("2. Veri Kaynağı (Simülasyon / Canlı)")
        weather_mode = st.radio(
            "Hava Durumu Modu",
            options=["simulation", "live"],
            format_func=lambda m: "Simülasyon Senaryosu" if m == "simulation" else "Canlı Veri (OpenWeather + Yedek)",
        )

        custom_weather = None
        sel_scenario = "sicak_dalga"
        lat_val, lon_val = ctrl.config.latitude, ctrl.config.longitude
        if weather_mode == "simulation":
            scen_opts = list(WEATHER_SCENARIOS.keys()) + ["ozel"]
            scen_names = {k: v[0] for k, v in WEATHER_SCENARIOS.items()} | {"ozel": "Özel İklim Değerleri"}
            sel_scenario = st.selectbox("İklim Senaryosu", options=scen_opts, index=1, format_func=lambda k: scen_names[k])
            if sel_scenario == "ozel":
                custom_weather = {
                    "base_temp": st.slider("Ortalama Sıcaklık (°C)", 5.0, 38.0, 26.0, 0.5),
                    "amp": st.slider("Günlük Genlik (±°C)", 2.0, 14.0, 7.5, 0.5),
                    "humidity": st.slider("Bağıl Nem (%)", 15.0, 95.0, 50.0, 1.0),
                    "wind": st.slider("Rüzgar Hızı (m/s)", 0.5, 15.0, 3.0, 0.5),
                    "rain_mm": st.slider("3 Saatlik Yağış (mm)", 0.0, 10.0, 0.0, 0.5),
                }
        else:
            c1, c2 = st.columns(2)
            with c1:
                lat_val = float(st.number_input("Enlem", min_value=-90.0, max_value=90.0, value=float(ctrl.config.latitude), format="%.2f"))
            with c2:
                lon_val = float(st.number_input("Boylam", min_value=-180.0, max_value=180.0, value=float(ctrl.config.longitude), format="%.2f"))

        with st.expander("🧪 Toprak Sensörünü Manuel Müdahale / Sıfırla"):
            cur_s = ctrl.current_sensor_state()
            m_ov = st.slider("Toprak Nemi (%)", 8.0, 42.0, float(cur_s["moisture_pct"]), 0.5)
            n_ov = st.slider("Azot - N (mg/kg)", 0.0, 100.0, float(cur_s["n_ppm"]), 1.0)
            p_ov = st.slider("Fosfor - P (mg/kg)", 0.0, 60.0, float(cur_s["p_ppm"]), 1.0)
            k_ov = st.slider("Potasyum - K (mg/kg)", 0.0, 300.0, float(cur_s["k_ppm"]), 5.0)
            ec_ov = st.slider("EC Tuzluluk (dS/m)", 0.2, 8.0, float(cur_s["ec_ds_m"]), 0.1)
            ph_ov = st.slider("Toprak pH", 4.5, 8.5, float(cur_s["ph"]), 0.1)
            b1, b2 = st.columns(2)
            if b1.button("Sensöre Uygula", use_container_width=True):
                ctrl.override_sensor(m_ov, n_ov, p_ov, k_ov, ec_ov, ph_ov)
                st.success("Sensör değerleri güncellendi.")
                st.rerun()
            if b2.button("Simülatörü Sıfırla", use_container_width=True):
                ctrl.reset_simulator()
                st.success("Simülatör sıfırlandı.")
                st.rerun()

        st.divider()
        st.subheader("3. HITL Onay ve Cooldown")
        req_approval = st.checkbox("Kullanıcı Onayı (HITL) Zorunlu", value=ctrl.require_approval)
        with st.expander("⏱️ Cooldown Parametreleri ve Zaman"):
            irr_cd_h = float(st.number_input("Sulama Cooldown (saat)", 0.0, 168.0, float(ctrl.cooldown_config.irrigation_cooldown_hours), 2.0))
            fert_cd_h = float(st.number_input("Gübreleme Cooldown (saat)", 0.0, 360.0, float(ctrl.cooldown_config.fertilization_cooldown_hours), 6.0))
            m_thr = float(st.number_input("Nem Düşüş Eşiği (%)", 1.0, 20.0, float(ctrl.cooldown_config.moisture_drop_threshold_pct), 0.5))
            n_thr = float(st.number_input("Azot Düşüş Eşiği (mg/kg)", 1.0, 50.0, float(ctrl.cooldown_config.n_drop_threshold_ppm), 1.0))

            t1, t2 = st.columns(2)
            if t1.button("⏩ +6 Saat", use_container_width=True):
                ctrl.advance_time(6.0, simulate_soil=True)
                st.rerun()
            if t2.button("⏭️ +24 Saat", use_container_width=True):
                ctrl.advance_time(24.0, simulate_soil=True)
                st.rerun()
            if st.button("🗑️ Cooldown Hafızasını Temizle", use_container_width=True):
                ctrl.clear_cooldown_memory()
                st.success("Cooldown hafızası temizlendi.")
                st.rerun()

        new_cd = CooldownConfig(
            enabled=True,
            irrigation_cooldown_hours=irr_cd_h,
            fertilization_cooldown_hours=fert_cd_h,
            moisture_drop_threshold_pct=m_thr,
            n_drop_threshold_ppm=n_thr,
        )
        ctrl.configure(
            crop=sel_crop,
            stage=sel_stage,
            days_since_sowing=sel_days,
            area_da=area_da,
            irrigation_efficiency=float(irr_sys),
            fertilizer_splits=splits,
            latitude=lat_val,
            longitude=lon_val,
            require_approval=req_approval,
            cooldown_config=new_cd,
        )

        st.divider()
        st.subheader("4. LLM Zenginleştirme")
        want_llm = st.checkbox("LLM Zenginleştirme (Opsiyonel)", value=ctrl.llm_enabled)
        if want_llm != ctrl.llm_enabled:
            active = ctrl.set_llm_enabled(want_llm)
            if want_llm and not active:
                st.warning("LLM anahtarı veya paketi bulunamadı; kural tabanlı modda devam ediliyor.")
        llm_stat = ctrl.llm_status()
        if llm_stat["enabled"]:
            st.caption(
                f"LLM Durumu: **Aktif** (`{llm_stat['configured_provider']}` / `{llm_stat['model_hint'] or 'auto'}`)"
            )
        else:
            key_note = "API anahtarı yok" if not llm_stat["has_api_key"] else "kapalı"
            st.caption(f"LLM Durumu: **Kural Tabanlı** ({key_note})")

        if st.button("🚀 Analizi ve İş Akışını Çalıştır", type="primary", use_container_width=True):
            ctrl.run_analysis(
                weather_mode=weather_mode,  # type: ignore[arg-type]
                weather_scenario=sel_scenario,
                custom_weather=custom_weather,
                apply_auto_actions=True,
            )
            st.rerun()

    # ------------------------------------------------------------------
    # ANA PANEL
    # ------------------------------------------------------------------
    st.title("🌾 Agent ve RAG Tabanlı Otonom Gübreleme ve Sulama Asistanı")
    pending_list = ctrl.pending_approvals()
    report = ctrl.last_report

    if pending_list:
        st.warning(
            f"🔔 **{len(pending_list)} adet eylem önerisi onayınızı bekliyor!** "
            f"`HITL Onay & Cooldown` sekmesinden Onayla / Reddet / Doz Düzenle kararı verebilirsiniz."
        )

    tab_dash, tab_hitl, tab_bench, tab_rep = st.tabs([
        "📊 Günlük Analiz & İş Akışı",
        f"✅ HITL Onay & Cooldown ({len(pending_list)} Bekleyen)",
        "📈 Sabit Takvim vs Akıllı Ajan Simülasyonu",
        "📄 Günlük Rapor & Dışa Aktarım",
    ])

    # ==================================================================
    # SEKME 1: GÜNLÜK ANALİZ & İŞ AKIŞI
    # ==================================================================
    with tab_dash:
        if report is None:
            st.info("Henüz analiz çalıştırılmadı. Sol menüden **Analizi ve İş Akışını Çalıştır** butonuna basın.")
        else:
            mode_label = "LLM + Kural Tabanlı" if report.llm_used else "Kural Tabanlı"
            st.caption(f"Rapor Üretim Modu: **{mode_label}** (`llm_used={report.llm_used}`)")
            # Üst özet metrikleri
            k1, k2, k3, k4, k5 = st.columns(5)
            k1.metric("Ürün / Evre", report.crop_name, report.stage_name)
            if report.sensor:
                k2.metric(
                    "Toprak Nemi",
                    f"%{report.sensor.moisture_pct:.1f}",
                    f"{report.sensor.moisture_trend_pct_per_day:+.1f} %/gün ({report.sensor.water_status})",
                )
            if report.climate:
                k3.metric("Referans ET0", f"{report.climate.et0_mm:.2f} mm/gün", f"Yağış: {report.climate.rain_forecast_mm:.1f} mm")
            if report.irrigation:
                irr_lbl = f"{report.irrigation['gross_mm']:.1f} mm" if report.irrigation["irrigate"] else "Gerekmiyor"
                k4.metric("FAO-56 Sulama", irr_lbl, f"Toplam: {report.irrigation['total_volume_m3']:.1f} m³")
            if report.fertilization:
                tot_f = sum(report.fertilization["products_kg_da"].values())
                k5.metric("Gübre Önerisi", f"{tot_f:.1f} kg/da", f"{len(report.fertilization['products_kg_da'])} ticari ürün")

            # İş Akışı Adımları (Görsel Kartlar)
            st.subheader("⚙️ İş Akışı Adımları (Pipeline)")
            step_cols = st.columns(max(1, len(report.steps)))
            for col, st_rec in zip(step_cols, report.steps):
                col.markdown(render_step_card_html(st_rec), unsafe_allow_html=True)

            st.write("")
            # Önerilen Eylemler ve Uyarılar
            act_col, warn_col = st.columns([3, 2])
            with act_col:
                st.subheader("📋 Bugünün Eylem Planı")
                for a in report.actions:
                    amt_txt = f" — **{a.amount:g} {a.unit}**" if a.amount is not None else ""
                    status_tag = f" `[{a.approval_status}]`" if a.approval_status else ""
                    cites = " " + "".join(f"[{c}]" for c in a.citations) if a.citations else ""
                    st.markdown(f"- **{a.title}**{amt_txt}{status_tag}{cites}\n  - _{a.reason}_")
            with warn_col:
                st.subheader("⚠️ Uyarılar ve Guardrail")
                if report.warnings:
                    for w in report.warnings:
                        st.warning(w)
                else:
                    st.success("Aktif sistem veya sensör uyarısı bulunmuyor.")

            st.divider()
            left_col, right_col = st.columns(2)

            # Sol: İklim + FAO-56 Hesaplama Detayı
            with left_col:
                st.subheader("🌤️ İklim Ajanı Değerlendirmesi")
                if report.climate:
                    c = report.climate
                    st.write(c.summary)
                    st.caption(
                        f"Sıcaklık: **{c.temp_min_c}..{c.temp_max_c} °C** | Nem: **%{c.humidity_mean}** | "
                        f"Rüzgar (2m): **{c.wind_2m_ms} m/s** | Efektif Yağış: **{c.effective_rain_mm} mm** | "
                        f"Yöntem: _{c.et0_method}_ | Kaynak: `{c.data_source}`"
                    )
                    st.info(f"🕒 **Önerilen Sulama Zamanı:** {c.irrigation_timing}")
                    for rf in c.risks:
                        st.error(f"**[{rf.code} - {rf.severity.upper()}]** {rf.message}")

                st.subheader("🧮 FAO-56 Deterministik Doz Hesabı")
                if report.irrigation:
                    ir = report.irrigation
                    st.markdown(
                        f"- **Su Dengesi:** ETc `{ir['etc_mm']} mm` | TAW `{ir['taw_mm']} mm` | "
                        f"RAW `{ir['raw_mm']} mm` | Tahmini Tükenme `{ir['depletion_mm']} mm`\n"
                        f"- **Nem Projeksiyonu:** Tahmini `%{ir['predicted_moisture_pct']}` → Hedef `%{ir['target_moisture_pct']}`\n"
                        f"- **Sulama Dozu:** Net `{ir['net_mm']} mm`, Brüt `{ir['gross_mm']} mm`, "
                        f"Toplam `{ir['total_volume_m3']} m³` ({report.area_da:g} da)"
                    )
                if report.fertilization:
                    fp = report.fertilization
                    nut_str = ", ".join(f"**{k}**: {v} kg/da" for k, v in fp["nutrients_kg_da"].items())
                    st.markdown(f"- **Saf Besin İhtiyacı:** {nut_str}")
                    if fp["products_kg_da"]:
                        prod_rows = [
                            {
                                "Ticari Gübre": k,
                                "Birim Doz (kg/da)": v,
                                "Uygulama Başına (kg/da)": fp["per_application_kg_da"].get(k, v),
                                f"Toplam ({report.area_da:g} da, kg)": fp["products_total_kg"].get(k, 0.0),
                            }
                            for k, v in fp["products_kg_da"].items()
                        ]
                        st.dataframe(prod_rows, use_container_width=True, hide_index=True)

            # Sağ: Toprak Sensörü Analizi + Zaman Serisi Grafiği
            with right_col:
                st.subheader("📡 Toprak Sensörü Analizi")
                if report.sensor:
                    s = report.sensor
                    st.write(s.summary)
                    param_rows = [
                        {
                            "Parametre": "Toprak Nemi",
                            "Değer": f"%{s.moisture_pct}",
                            "Hedef Aralık": f"%{ctrl.config.stage_obj.moisture_min:g}-{ctrl.config.stage_obj.moisture_max:g}",
                            "Durum": s.water_status.upper(),
                        }
                    ] + [
                        {
                            "Parametre": p.name,
                            "Değer": f"{p.value} {p.unit}".strip(),
                            "Hedef Aralık": p.target,
                            "Durum": p.status.upper(),
                        }
                        for p in s.parameters
                    ]
                    st.dataframe(param_rows, use_container_width=True, hide_index=True)

                if ctrl.sensor_source.history:
                    st.markdown("**Son Saatlik Toprak Nemi ve Sıcaklık Eğrisi**")
                    chart_data = [
                        {
                            "Zaman": r["timestamp"].strftime("%m-%d %H:%M")
                            if hasattr(r["timestamp"], "strftime")
                            else str(r["timestamp"]),
                            "Toprak Nemi (%)": r["moisture"],
                            "Sıcaklık (°C)": r["temp"],
                        }
                        for r in ctrl.sensor_source.history[-36:]
                    ]
                    st.line_chart(chart_data, x="Zaman", y=["Toprak Nemi (%)", "Sıcaklık (°C)"])

            st.divider()
            # RAG Kaynaklı Öneriler ve Canlı Soru-Cevap
            st.subheader("📚 RAG Ajanı Kaynaklı Zirai Öneriler")
            if report.guidance and report.guidance.points:
                st.caption(report.guidance.summary)
                for pt in report.guidance.points:
                    cite_str = "" if "[" in pt.text else (" " + "".join(f"[{c}]" for c in pt.citations))
                    st.markdown(f"- **[{pt.topic.upper()}]** {pt.text}{cite_str}")
                with st.expander("📖 Kullanılan Kaynak ve Kanıt Referansları"):
                    for src in report.guidance.sources:
                        st.markdown(f"- `{src}`")
            else:
                st.info("Bu çalıştırmada RAG önerisi bulunmuyor veya vektör deposu devre dışı.")

            with st.expander("🔎 Zirai Bilgi Tabanına Doğrudan Soru Sor (RAG Arama)"):
                q_text = st.text_input(
                    "Sorunuz",
                    value=f"{report.crop_name} {report.stage_name} döneminde sulama ve gübreleme nasıl yapılmalı?",
                )
                if st.button("Bilgi Tabanında Ara"):
                    rag_res = ctrl.ask_knowledge_base(q_text, crop=report.crop)
                    st.markdown(f"**Yanıt:** {rag_res['answer']}")
                    if rag_res["citations"]:
                        st.markdown("**Kaynaklar:** " + " | ".join(f"`{c}`" for c in rag_res["citations"]))

    # ==================================================================
    # SEKME 2: HITL ONAY & COOLDOWN YÖNETİMİ
    # ==================================================================
    with tab_hitl:
        st.subheader("⏱️ Cooldown (Bekleme Süresi) ve Durum Hafızası")
        cd_cards = ctrl.cooldown_overview()
        cd_col1, cd_col2 = st.columns(2)
        for col, item in zip((cd_col1, cd_col2), cd_cards):
            ev = item["evaluation"]
            mem = item["memory"]
            title_lbl = "💧 Sulama Hafızası" if item["action_type"] == "sulama" else "🧪 Gübreleme Hafızası"
            with col:
                st.markdown(f"#### {title_lbl}")
                if ev.suppressed:
                    st.warning(f"**Durum: AKTİF (Bastırılıyor)** — Kalan: **{ev.remaining_hours:.1f} saat**\n\n{ev.reason}")
                elif ev.status == "broken_by_threshold":
                    st.error(f"**Durum: EŞİK DEĞİŞİMİYLE KIRILDI**\n\n{ev.reason}")
                else:
                    st.success(f"**Durum: {ev.status.upper()}** — {ev.reason}")

                if mem is not None:
                    sn = mem.sensor_snapshot
                    st.caption(
                        f"Son Uygulama: `{mem.last_ts.strftime('%Y-%m-%d %H:%M')}` | "
                        f"Miktar: **{mem.applied_amount:g} {mem.unit}** (`{mem.decision_status}`) | "
                        f"Kayıtlı Sensör: Nem `%{sn.moisture_pct}`, N `{sn.n_ppm}`, P `{sn.p_ppm}`, K `{sn.k_ppm}`"
                    )

        st.divider()
        st.subheader("🗳️ Onay Bekleyen Eylem Önerileri (Human-in-the-Loop)")
        if not pending_list:
            st.info("Şu anda onay bekleyen (`pending`) bir sulama veya gübreleme önerisi yok.")
        else:
            for prop in pending_list:
                act_label = "💧 Sulama Önerisi" if prop.action_type == "sulama" else "🧪 Gübreleme Önerisi"
                with st.form(key=f"hitl_form_{prop.approval_id}"):
                    st.markdown(
                        f"#### #{prop.approval_id} — {act_label}: **{prop.proposed_amount:g} {prop.unit}** "
                        f"(`{prop.crop}` / `{prop.stage}`)"
                    )
                    st.write(f"**Sistem Gerekçesi:** {prop.system_reason}")
                    sn = prop.sensor_snapshot
                    st.caption(
                        f"Öneri Anı Sensör Özeti: Nem `%{sn.moisture_pct}` | N `{sn.n_ppm}` | "
                        f"P `{sn.p_ppm}` | K `{sn.k_ppm}` mg/kg | EC `{sn.ec_ds_m}` dS/m | pH `{sn.ph}`"
                    )
                    if prop.action_type == "gubreleme" and prop.proposed_details.get("products_kg_da"):
                        st.caption(
                            "Önerilen Ürünler: "
                            + ", ".join(f"{k}: {v} kg/da" for k, v in prop.proposed_details["products_kg_da"].items())
                        )

                    f_c1, f_c2, f_c3 = st.columns([2, 2, 3])
                    with f_c1:
                        decision_choice = st.radio(
                            "Karar",
                            options=["approved", "modified", "rejected"],
                            format_func=lambda s: (
                                "✅ Onayla" if s == "approved" else ("✏️ Doz Düzenle" if s == "modified" else "❌ Reddet")
                            ),
                            key=f"choice_{prop.approval_id}",
                        )
                    with f_c2:
                        mod_val = float(
                            st.number_input(
                                f"Düzenlenen Miktar ({prop.unit})",
                                min_value=0.1,
                                max_value=500.0,
                                value=max(0.5, float(prop.proposed_amount)),
                                step=1.0,
                                key=f"mod_{prop.approval_id}",
                            )
                        )
                    with f_c3:
                        reason_val = st.text_input(
                            "Karar Gerekçesi (SQLite'a kaydedilir)",
                            placeholder="Örn: Su kısıtı nedeniyle doz %30 azaltıldı / Uygun görüldü",
                            key=f"reason_{prop.approval_id}",
                        )

                    submitted = st.form_submit_button("💾 Kararı SQLite'a Kaydet ve Uygula", type="primary")
                    if submitted:
                        try:
                            resolved = ctrl.resolve_hitl(
                                approval_id=prop.approval_id,  # type: ignore[arg-type]
                                status=decision_choice,  # type: ignore[arg-type]
                                modified_amount=mod_val if decision_choice == "modified" else None,
                                reason=reason_val or f"Arayüz üzerinden '{decision_choice}' kararı verildi.",
                                apply_actions=True,
                            )
                            st.success(
                                f"Onay #{resolved.approval_id} `{resolved.status}` olarak kaydedildi "
                                f"(Nihai doz: {resolved.effective_amount:g} {resolved.unit})."
                            )
                            st.rerun()
                        except Exception as exc:
                            st.error(f"Karar işlenemedi: {exc}")

        st.divider()
        h_col1, h_col2 = st.columns(2)
        with h_col1:
            st.subheader("🗂️ SQLite HITL Onay Geçmişi (`approval_logs`)")
            app_rows = ctrl.approval_history(limit=20)
            if app_rows:
                clean_app = [
                    {
                        "ID": r["id"],
                        "Zaman": r["decided_ts"] or r["created_ts"],
                        "Eylem": r["action_type"],
                        "Durum": r["status"],
                        "Önerilen": f"{r['proposed_amount']} {r['unit']}",
                        "Nihai": f"{r['final_amount']} {r['unit']}" if r["final_amount"] is not None else "-",
                        "Kullanıcı Gerekçesi": r["user_reason"] or "-",
                    }
                    for r in app_rows
                ]
                st.dataframe(clean_app, use_container_width=True, hide_index=True)
            else:
                st.caption("Henüz HITL onay kaydı bulunmuyor.")

        with h_col2:
            st.subheader("📜 SQLite Karar İzleri (`decision_logs`)")
            dec_rows = ctrl.decision_history(limit=20)
            if dec_rows:
                clean_dec = [
                    {
                        "ID": r["id"],
                        "Zaman": r["ts"],
                        "Karar": r["action"],
                        "Miktar": f"{r['amount']} {r['unit']}" if r["amount"] is not None else "-",
                        "Açıklama": r["reasoning"],
                    }
                    for r in dec_rows
                ]
                st.dataframe(clean_dec, use_container_width=True, hide_index=True)
            else:
                st.caption("Henüz karar logu bulunmuyor.")

    # ==================================================================
    # SEKME 3: SABİT TAKVİM vs AKILLI AJAN SİMÜLASYONU
    # ==================================================================
    with tab_bench:
        st.subheader("📈 Akıllı Ajan Sistemi vs Klasik Sabit Takvim Karşılaştırması")
        st.caption(
            "Aynı tarla, başlangıç toprak durumu ve günlük iklim dizisi üzerinde otonom ajan yaklaşımı "
            "ile periyodik sabit takvim yaklaşımını su/gübre kullanımı, stres ve karar farkları açısından kıyaslar."
        )

        with st.form("benchmark_form"):
            b1, b2, b3, b4 = st.columns(4)
            with b1:
                b_crop = st.selectbox(
                    "Ürün",
                    options=list(CROPS.keys()),
                    index=list(CROPS.keys()).index(ctrl.config.crop),
                    format_func=lambda k: CROPS[k].name,
                )
            with b2:
                b_stages = [s.key for s in get_crop(b_crop).stages]
                b_stage = st.selectbox(
                    "Gelişim Evresi",
                    options=b_stages,
                    index=b_stages.index("ciceklenme"),
                    format_func=lambda k: get_crop(b_crop).stage(k).name,
                )
            with b3:
                b_days = int(st.slider("Simülasyon Süresi (Gün)", min_value=7, max_value=60, value=21, step=1))
            with b4:
                b_prof = st.selectbox(
                    "İklim Senaryo Profili",
                    options=list(SCENARIO_PRESETS.keys()),
                    format_func=lambda k: PROFILE_LABELS.get(k, k),
                )

            def_sched = FixedScheduleConfig.for_crop(b_crop, b_stage)
            s1, s2, s3, s4 = st.columns(4)
            with s1:
                cal_irr_days = int(st.number_input("Sabit Sulama Aralığı (Gün)", 1, 15, def_sched.irrigation_interval_days))
            with s2:
                cal_irr_mm = float(st.number_input("Sabit Sulama Dozu (Brüt mm)", 5.0, 80.0, def_sched.irrigation_gross_mm, 2.0))
            with s3:
                cal_fert_days = int(st.number_input("Sabit Gübreleme Aralığı (Gün)", 2, 30, def_sched.fertilization_interval_days))
            with s4:
                cal_n_kg = float(st.number_input("Sabit Saf Azot Dozu (kg/da)", 0.0, 12.0, def_sched.fertilizer_npk_kg_da[0], 0.5))

            run_b = st.form_submit_button("▶️ Karşılaştırma Simülasyonunu Çalıştır", type="primary")
            if run_b:
                custom_sched = FixedScheduleConfig(
                    irrigation_interval_days=cal_irr_days,
                    irrigation_gross_mm=cal_irr_mm,
                    fertilization_interval_days=cal_fert_days,
                    fertilizer_npk_kg_da=(cal_n_kg, def_sched.fertilizer_npk_kg_da[1], def_sched.fertilizer_npk_kg_da[2]),
                )
                ctrl.run_schedule_comparison(
                    crop=b_crop,
                    stage=b_stage,
                    days=b_days,
                    area_da=ctrl.config.area_da,
                    climate_profile=b_prof,
                    fixed_schedule=custom_sched,
                )

        bench = ctrl.last_benchmark
        if bench is not None:
            sm = bench.summary
            m1, m2, m3, m4, m5 = st.columns(5)
            m1.metric(
                "Ajan Toplam Su",
                f"{bench.smart.total_water_m3:.1f} m³",
                f"{-sm.water_saved_m3:+.1f} m³ ({-sm.water_saved_pct:+.1f}%)",
                delta_color="inverse",
            )
            m2.metric(
                "Ajan Ticari Gübre",
                f"{bench.smart.total_commercial_fertilizer_kg:.1f} kg",
                f"{-sm.fertilizer_saved_kg:+.1f} kg ({-sm.fertilizer_saved_pct:+.1f}%)",
                delta_color="inverse",
            )
            m3.metric(
                "Hedef Nemde Kalma",
                f"{bench.smart.in_target_range_days}/{bench.days} gün",
                f"{sm.target_days_gained:+d} gün fark",
            )
            m4.metric(
                "Kritik Stres Günü",
                f"{bench.smart.critical_stress_days} gün",
                f"Takvim: {bench.fixed_calendar.critical_stress_days} gün",
            )
            m5.metric(
                "Farklı Karar Günü",
                f"{sm.differing_decision_days}/{bench.days} gün",
                f"Drenaj farkı: {-sm.drainage_reduced_pct_pts:+.1f} puan",
            )

            # SVG Hedef Bantlı Toprak Nemi Grafiği
            st.markdown(bench.to_svg_moisture_chart(), unsafe_allow_html=True)

            series = bench.to_chart_series()
            ch1, ch2 = st.columns(2)
            with ch1:
                st.markdown("**Kümülatif Sulama Suyu Tüketimi (m³)**")
                st.line_chart(
                    series["cumulative_water"],
                    x="Gün",
                    y=["Akıllı Ajan Kümülatif Su (m³)", "Sabit Takvim Kümülatif Su (m³)"],
                )
            with ch2:
                st.markdown("**Kümülatif Ticari Gübre Kullanımı (kg/da)**")
                st.line_chart(
                    series["cumulative_fertilizer"],
                    x="Gün",
                    y=["Akıllı Ajan Kümülatif Gübre (kg/da)", "Sabit Takvim Kümülatif Gübre (kg/da)"],
                )

            st.markdown("**Günlük Uygulanan Sulama Suyu ve Yağış (mm)**")
            st.bar_chart(
                series["daily_water"],
                x="Gün",
                y=["Akıllı Ajan (mm)", "Sabit Takvim (mm)", "Yağış (mm)"],
            )

            st.markdown("#### Sayısal Kıyaslama Özeti")
            st.dataframe(bench.to_summary_rows(), use_container_width=True, hide_index=True)

            st.markdown("#### Gün Gün Adım ve Karar Farkları")
            daily_rows = bench.to_daily_rows()
            st.dataframe(daily_rows, use_container_width=True, hide_index=True)

            dl1, dl2 = st.columns(2)
            dl1.download_button(
                "📥 Karşılaştırma Raporunu İndir (.md)",
                data=bench.to_markdown(),
                file_name=f"karsilastirma_{bench.crop}_{bench.days}gun.md",
                mime="text/markdown",
            )
            dl2.download_button(
                "📥 Günlük Karşılaştırma Verisini İndir (.csv)",
                data=_rows_to_csv(daily_rows),
                file_name=f"karsilastirma_{bench.crop}_{bench.days}gun.csv",
                mime="text/csv",
            )

    # ==================================================================
    # SEKME 4: GÜNLÜK RAPOR
    # ==================================================================
    with tab_rep:
        if report is None:
            st.info("Rapor görüntülemek için önce analizi çalıştırın.")
        else:
            r_dl1, r_dl2 = st.columns(2)
            r_dl1.download_button(
                "📥 Günlük Raporu İndir (.md)",
                data=report.to_markdown(),
                file_name=f"rapor_{report.crop}_{report.report_date.isoformat()}.md",
                mime="text/markdown",
            )
            r_dl2.download_button(
                "📥 Yapılandırılmış Raporu İndir (.json)",
                data=json.dumps(report.model_dump(mode="json"), ensure_ascii=False, indent=2),
                file_name=f"rapor_{report.crop}_{report.report_date.isoformat()}.json",
                mime="application/json",
            )
            st.divider()
            st.markdown(report.to_markdown())


if __name__ == "__main__":
    main()
