"""Bug 7 (SEED_DOCUMENTS co-indexing) ve R2 (genişletilmiş Türkçe agronomi bilgi tabanı) testleri."""
import shutil
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.documents import GUIDES_DIR, load_directory, load_file

EXPECTED_GUIDE_CROPS = {
    "bugday_rehber.md": "bugday",
    "domates_rehber.md": "domates",
    "fao56_sulama_rehberi.md": "genel",
    "fertigasyon_ve_besin_yonetimi.md": "genel",
    "ec_tuzluluk_ph_yonetimi.json": "genel",
    "domates_iklim_stresi_sorun_giderme.json": "domates",
    "bugday_iklim_stresi_sorun_giderme.txt": "bugday",
    "genel_agronomi_ilkeleri.txt": "genel",
}


@pytest.fixture
def rag_mod():
    pytest.importorskip("langchain_chroma")
    pytest.importorskip("langchain_text_splitters")
    from rag import vector_store
    return vector_store


def _make_store(rag_mod, tmp_path, data_dir, name="kb"):
    return rag_mod.AgriVectorStore(
        persist_directory=tmp_path / f"db_{name}",
        collection_name=name,
        embeddings=rag_mod.HashEmbeddings(),
        data_dir=data_dir,
    )


# ----------------------------------------------------------------------------
# R2: Doküman yükleme ve metadata testleri
# ----------------------------------------------------------------------------
def test_load_directory_loads_all_guides_and_metadata():
    docs = load_directory()
    assert docs

    loaded_sources = {d.metadata["source"] for d in docs}
    assert set(EXPECTED_GUIDE_CROPS) <= loaded_sources

    for doc in docs:
        assert doc.text.strip(), f"Boş metin: {doc.metadata}"
        section = doc.metadata.get("section", "")
        assert section.strip(), f"Boş section metadata: {doc.metadata}"
        assert not section.isdigit(), f"Sayısal section (JSON 'title' eksik olabilir): {doc.metadata}"
        src = doc.metadata["source"]
        if src in EXPECTED_GUIDE_CROPS:
            assert doc.metadata["crop"] == EXPECTED_GUIDE_CROPS[src]


def test_load_directory_crop_filtering():
    tomato_docs = load_directory(crop="domates")
    tomato_sources = {d.metadata["source"] for d in tomato_docs}
    assert "domates_iklim_stresi_sorun_giderme.json" in tomato_sources
    assert "fao56_sulama_rehberi.md" in tomato_sources
    assert all(d.metadata["crop"] in ("domates", "genel") for d in tomato_docs)
    assert not any("bugday" in s for s in tomato_sources)

    wheat_docs = load_directory(crop="bugday")
    wheat_sources = {d.metadata["source"] for d in wheat_docs}
    assert "bugday_iklim_stresi_sorun_giderme.txt" in wheat_sources
    assert "ec_tuzluluk_ph_yonetimi.json" in wheat_sources
    assert all(d.metadata["crop"] in ("bugday", "genel") for d in wheat_docs)
    assert not any("domates" in s for s in wheat_sources)


def test_txt_guides_paragraphs_fit_chunk_budget():
    for fname in ("bugday_iklim_stresi_sorun_giderme.txt", "genel_agronomi_ilkeleri.txt"):
        docs = load_file(GUIDES_DIR / fname)
        assert len(docs) == 1
        body = docs[0].text.split("\n", 1)[1]
        paragraphs = [p.strip() for p in body.split("\n\n") if p.strip()]
        assert len(paragraphs) >= 4
        for p in paragraphs:
            assert 200 <= len(p) <= 580, f"{fname} paragraf boyutu sınırı aşıyor ({len(p)}): {p[:60]}"


# ----------------------------------------------------------------------------
# Bug 7: SEED_DOCUMENTS co-indexing testleri
# ----------------------------------------------------------------------------
def test_seed_documents_coindexed_with_guides_by_default(rag_mod, tmp_path):
    vs = _make_store(rag_mod, tmp_path, ROOT / "data", "default_seed")
    stats = vs.index()
    assert stats.files >= len(EXPECTED_GUIDE_CROPS)
    assert stats.used_seed is True
    assert stats.chunks_added > 0

    raw_metas = vs._store.get(include=["metadatas"])["metadatas"]
    indexed_sources = {m["source"] for m in raw_metas}
    assert all(src in indexed_sources for src in EXPECTED_GUIDE_CROPS)
    assert any(src.startswith("seed:") for src in indexed_sources)
    assert "data/crops.py" in indexed_sources

    seed_resp = vs.search("FAO-56 Penman-Monteith Hargreaves RAW kolay alınabilir su", k=6)
    assert seed_resp.has_evidence
    assert any(e.source.startswith("seed:") for e in seed_resp.evidences)


def test_seed_opt_out_and_backward_compat(rag_mod, tmp_path):
    d = tmp_path / "data" / "guides"
    d.mkdir(parents=True)
    for name in ("bugday_rehber.md", "domates_rehber.md"):
        shutil.copy(GUIDES_DIR / name, d / name)

    # include_seed=False -> seed hariç, crop table dahil
    vs_no_seed = _make_store(rag_mod, tmp_path, tmp_path / "data", "no_seed")
    st_no_seed = vs_no_seed.index(include_seed=False)
    assert st_no_seed.files == 2
    assert st_no_seed.used_seed is False
    metas_no_seed = vs_no_seed._store.get(include=["metadatas"])["metadatas"]
    sources_no_seed = {m["source"] for m in metas_no_seed}
    assert not any(s.startswith("seed:") for s in sources_no_seed)
    assert "data/crops.py" in sources_no_seed

    # include_crop_table=False -> geriye dönük uyumluluk: include_seed varsayılanı False
    vs_files_only = _make_store(rag_mod, tmp_path, tmp_path / "data", "files_only")
    st_files_only = vs_files_only.index(include_crop_table=False)
    assert st_files_only.files == 2
    assert st_files_only.used_seed is False
    metas_files_only = vs_files_only._store.get(include=["metadatas"])["metadatas"]
    sources_files_only = {m["source"] for m in metas_files_only}
    assert sources_files_only == {"bugday_rehber.md", "domates_rehber.md"}

    # include_crop_table=False, include_seed=True -> dosyalar + seed, crop table yok
    vs_seed_and_files = _make_store(rag_mod, tmp_path, tmp_path / "data", "seed_files")
    st_sf = vs_seed_and_files.index(include_crop_table=False, include_seed=True)
    assert st_sf.files == 2
    assert st_sf.used_seed is True
    metas_sf = vs_seed_and_files._store.get(include=["metadatas"])["metadatas"]
    sources_sf = {m["source"] for m in metas_sf}
    assert "seed:fao56_ozet" in sources_sf
    assert "data/crops.py" not in sources_sf


# ----------------------------------------------------------------------------
# R2: RAG vektör arama ve Türkçe atıf doğrulaması
# ----------------------------------------------------------------------------
@pytest.mark.parametrize(
    ("query", "crop", "expected_source"),
    [
        ("Penman-Monteith Hargreaves ET0 sulama randımanı damla yağmurlama", None, "fao56_sulama_rehberi.md"),
        ("damla sulama fertigasyon bölünmüş azot yoğun yağış erteleme DAP Potasyum Sülfat", None, "fertigasyon_ve_besin_yonetimi.md"),
        ("yıkama sulaması leaching fraction yüksek pH Amonyum Sülfat EC eşiği", None, "ec_tuzluluk_ph_yonetimi.json"),
        ("domates yüksek sıcaklık 35 derece polen canlılığı çiçek dökümü tozlaşma stresi", "domates", "domates_iklim_stresi_sorun_giderme.json"),
        ("domates çiçek ucu çürüklüğü kalsiyum alımı kurak ıslak dalgalanma", "domates", "domates_iklim_stresi_sorun_giderme.json"),
        ("buğday başaklanma 30 derece ısı stresi rüzgar yağış yatma lodging", "bugday", "bugday_iklim_stresi_sorun_giderme.txt"),
        ("donmuş sensör anomali kalibrasyon drenaj azot yıkanması", None, "genel_agronomi_ilkeleri.txt"),
    ],
)
def test_vector_store_retrieves_all_agronomy_topics(rag_mod, tmp_path, query, crop, expected_source):
    vs = _make_store(rag_mod, tmp_path, ROOT / "data", "topics")
    vs.index()

    resp = vs.search(query, k=5, crop=crop)
    assert resp.has_evidence
    sources = [e.source for e in resp.evidences]
    assert expected_source in sources, f"Beklenen '{expected_source}' bulunamadı; dönen: {sources}"

    if crop:
        assert all(e.crop in (crop, "genel") for e in resp.evidences)

    ans = vs.answer(query, crop=crop, k=5)
    assert ans.citations
    assert "[" in ans.text
