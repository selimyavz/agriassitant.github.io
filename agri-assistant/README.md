# Agent ve RAG Tabanlı Otonom Gübreleme ve Sulama Asistanı (BST207)

MVP ürünleri: **Domates** ve **Buğday**.

```
agri_assistant/
├── data/          # FAZ 1 & 4: crops.py, documents.py, logger.py (SQLite), guides/, vector_db/
├── tools/         # FAZ 1: iot_mock.py, weather.py | FAZ 2: calculator.py (FAO-56)
├── rag/           # FAZ 2: vector_store.py (LangChain + ChromaDB), seed_data.py
├── agents/        # FAZ 3: climate_agent, sensor_agent, rag_agent, schemas (Pydantic), llm, base
├── workflow/      # FAZ 3-5: pipeline.py, report.py, hitl.py, cooldown.py, benchmark.py
├── app/           # FAZ 5: streamlit_app.py (web arayüzü), controller.py (UI iş mantığı)
├── examples/      # FAZ 3: demo_scenario.py (uçtan uca çok günlük senaryo)
└── tests/         # FAZ 1-5: birim ve entegrasyon testleri (test_phase1..5.py)
```

## Kurulum
```powershell
pip install -r requirements.txt
copy .env.example .env
```

## Çalıştırma (Proje Kök Dizininden)
```powershell
# 1) Tüm birim testlerini çalıştır
python -m pytest tests -q

# 2) Streamlit kullanıcı arayüzünü başlat (FAZ 5)
streamlit run app/streamlit_app.py

# 3) Sabit Takvim vs Akıllı Ajan karşılaştırma simülasyonunu terminalden çalıştır (FAZ 5)
python -m workflow.benchmark --crop domates --stage ciceklenme --days 21 --profile degisken

# 4) 5 günlük kapalı döngü örnek senaryo (FAZ 3)
python examples/demo_scenario.py --no-llm
```

## Mimari Özeti
**Veri Getirme** (hava + IoT sensör → İklim ve Sensör ajanları) → **Vektör Tarama** (RAG ajanı, kaynak atıflı) → **Doz Hesaplama** (`tools/calculator.py`, FAO-56 deterministik) → **Cooldown ve HITL Onay** (durum hafızası + Onayla / Reddet / Doz Düzenle, SQLite kalıcılığı) → **Günlük Rapor** (Markdown / JSON).
