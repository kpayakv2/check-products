"""Unit tests for local embedding model loading, 384-dim guards, and taxonomy re-embed helpers."""
from __future__ import annotations

from pathlib import Path
import numpy as np
import pytest

from scripts.reembed_taxonomy_nodes import (
    build_node_text,
    compute_node_embeddings,
    compute_train_centroids,
)
from src.api import dependencies
from src.core.advanced_models import SentenceTransformerModel
from src.core.fresh_implementations import ThaiTextProcessor
from src.utils.legacy_dataset import LegacyProduct

REPO_ROOT = Path(__file__).resolve().parents[2]
FINETUNED_MODEL_DIR = REPO_ROOT / "model_cache" / "minilm-thai-products-v1"
# ไดเรกทอรีที่มีใน git เสมอ — ทดสอบการแปลง path สัมพัทธ์ได้โดยไม่ต้องมีไฟล์โมเดล (model_cache/ ไม่อยู่ใน git)
RELATIVE_DIR = "tests/fixtures"


def test_resolve_embedding_model_name_defaults_when_unset(monkeypatch):
    monkeypatch.delenv("EMBEDDING_MODEL_PATH", raising=False)
    monkeypatch.setattr("dotenv.load_dotenv", lambda *args, **kwargs: False, raising=False)

    assert dependencies.resolve_embedding_model_name() == dependencies.DEFAULT_EMBEDDING_MODEL


def test_resolve_embedding_model_name_resolves_relative_and_missing(monkeypatch, tmp_path):
    monkeypatch.setattr("dotenv.load_dotenv", lambda *args, **kwargs: False, raising=False)

    monkeypatch.setenv("EMBEDDING_MODEL_PATH", RELATIVE_DIR)
    resolved = dependencies.resolve_embedding_model_name()
    assert Path(resolved).resolve() == (REPO_ROOT / RELATIVE_DIR).resolve()

    missing_dir = tmp_path / "does_not_exist"
    monkeypatch.setenv("EMBEDDING_MODEL_PATH", str(missing_dir))
    with pytest.raises(FileNotFoundError):
        dependencies.resolve_embedding_model_name()


def test_initialize_embedding_model_rejects_wrong_dimension(monkeypatch):
    class WrongDimModel:
        def __init__(self, model_name: str):
            self.model_name = model_name

        def get_dimension(self) -> int:
            return 768

    monkeypatch.setitem(dependencies.app_state, "embedding_model", None)
    monkeypatch.setattr(dependencies, "resolve_embedding_model_name", lambda: "fake-768-model")
    monkeypatch.setattr(dependencies, "SentenceTransformerModel", WrongDimModel)

    with pytest.raises(ValueError, match="384-dim"):
        dependencies.initialize_embedding_model()

    assert dependencies.app_state["embedding_model"] is None


def test_resolve_dedup_embedding_model_name_defaults_and_resolves(monkeypatch, tmp_path):
    monkeypatch.delenv("DEDUP_EMBEDDING_MODEL_PATH", raising=False)
    monkeypatch.setattr("dotenv.load_dotenv", lambda *args, **kwargs: False, raising=False)

    assert dependencies.resolve_dedup_embedding_model_name() == dependencies.DEFAULT_DEDUP_EMBEDDING_MODEL

    monkeypatch.setenv("DEDUP_EMBEDDING_MODEL_PATH", RELATIVE_DIR)
    resolved = dependencies.resolve_dedup_embedding_model_name()
    assert Path(resolved).resolve() == (REPO_ROOT / RELATIVE_DIR).resolve()

    missing_dir = tmp_path / "missing_dedup_model"
    monkeypatch.setenv("DEDUP_EMBEDDING_MODEL_PATH", str(missing_dir))
    with pytest.raises(FileNotFoundError):
        dependencies.resolve_dedup_embedding_model_name()


def test_initialize_dedup_embedding_model_rejects_wrong_dim_and_reuses_same(monkeypatch):
    class WrongDimModel:
        def __init__(self, model_name: str):
            self.model_name = model_name

        def get_dimension(self) -> int:
            return 768

    monkeypatch.setitem(dependencies.app_state, "dedup_embedding_model", None)
    monkeypatch.setitem(dependencies.app_state, "embedding_model", None)
    monkeypatch.setattr(dependencies, "resolve_dedup_embedding_model_name", lambda: "fake-dedup-768")
    monkeypatch.setattr(dependencies, "SentenceTransformerModel", WrongDimModel)

    with pytest.raises(ValueError, match="384-dim"):
        dependencies.initialize_dedup_embedding_model()
    assert dependencies.app_state["dedup_embedding_model"] is None

    shared_model = object()
    monkeypatch.setitem(dependencies.app_state, "embedding_model", shared_model)
    monkeypatch.setattr(dependencies, "resolve_embedding_model_name", lambda: "same-model")
    monkeypatch.setattr(dependencies, "resolve_dedup_embedding_model_name", lambda: "same-model")
    assert dependencies.initialize_dedup_embedding_model() is shared_model


@pytest.mark.skipif(
    not FINETUNED_MODEL_DIR.is_dir(),
    reason="ไม่มีโมเดล fine-tune ในเครื่องนี้ (model_cache/ ไม่อยู่ใน git เช่นบน CI)",
)
def test_local_finetuned_model_loads_offline_and_outputs_384_dim():

    model = SentenceTransformerModel(model_name=str(FINETUNED_MODEL_DIR), device="cpu")
    assert model.get_dimension() == 384

    processor = ThaiTextProcessor(remove_all_spaces=True)
    texts = processor.process_batch([
        "ขันน้ำ 20A CS",
        "ยาสีฟันคอลเกต 150 กรัม",
        "หม้อหู - จระเข้ #22",
    ])
    embeddings = model.encode(texts)
    assert embeddings.shape == (3, 384)
    norms = np.linalg.norm(embeddings, axis=1)
    assert np.allclose(norms, 1.0, atol=1e-4)


def test_reembed_taxonomy_helpers_and_zero_leakage_centroids():
    nodes = [
        {"id": "parent-1", "name_th": "เครื่องครัว", "parent_id": None, "keywords": ["ครัว", "หม้อ"]},
        {"id": "child-1", "name_th": "หม้อ", "parent_id": "parent-1", "keywords": ["หม้อหู", "หม้อต้ม"]},
        {"id": "child-2", "name_th": "หมวดที่ไม่มีในtrain", "parent_id": "parent-1", "keywords": []},
    ]
    parent_names = {"parent-1": "เครื่องครัว"}

    assert build_node_text(nodes[1], "name", parent_names) == "หม้อ"
    assert build_node_text(nodes[1], "name_with_parent", parent_names) == "หม้อ (เครื่องครัว)"
    assert build_node_text(nodes[0], "name_with_parent", parent_names) == "เครื่องครัว"
    assert build_node_text(nodes[1], "keywords", parent_names) == "หม้อ หม้อหู หม้อต้ม"

    class Deterministic384Model:
        def __init__(self):
            self.seen_texts: list[str] = []

        def encode(self, texts):
            self.seen_texts.extend(texts)
            vecs = []
            for text in texts:
                v = np.zeros(384, dtype=np.float32)
                for idx, ch in enumerate(text):
                    v[(ord(ch) + idx) % 384] += 1.0
                vecs.append(v)
            return np.vstack(vecs)

    legacy_sample = [
        LegacyProduct("1", "หม้อต้ม A", "หม้อต้ม A", "เครื่องครัว", "หม้อ"),
        LegacyProduct("2", "หม้อต้ม B", "หม้อต้ม B", "เครื่องครัว", "หม้อ"),
        LegacyProduct("3", "หม้อต้ม C", "หม้อต้ม C", "เครื่องครัว", "หม้อ"),
        LegacyProduct("4", "หม้อต้ม D", "หม้อต้ม D", "เครื่องครัว", "หม้อ"),
        LegacyProduct("5", "หม้อต้ม E", "หม้อต้ม E", "เครื่องครัว", "หม้อ"),
    ]

    model = Deterministic384Model()
    centroids = compute_train_centroids(nodes, model, legacy_products=legacy_sample, seed=42)
    assert set(centroids.keys()) == {"parent-1", "child-1", "child-2"}
    for vec in centroids.values():
        assert vec.shape == (384,)
        assert np.isclose(np.linalg.norm(vec), 1.0, atol=1e-5)

    # Zero leakage: test-split item from legacy_sample must NOT be encoded when computing centroids.
    from src.utils.legacy_dataset import stratified_split

    train_items, test_items = stratified_split(legacy_sample, test_ratio=0.2, seed=42)
    assert len(test_items) == 1
    assert test_items[0].name not in model.seen_texts
    assert all(t.name in model.seen_texts for t in train_items)

    # Also verify compute_node_embeddings in standard mode
    name_embs = compute_node_embeddings(nodes, Deterministic384Model(), mode="name")
    assert set(name_embs.keys()) == {"parent-1", "child-1", "child-2"}
    assert all(v.shape == (384,) for v in name_embs.values())
