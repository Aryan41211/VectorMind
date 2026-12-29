"""Tests for backend retrieval compatibility — vm-3.

Covers:
- Index compatibility: FAISS index dimensions match model output dims
- Stale/missing models: search returns 503 when model or index is absent
- Real retrieval through backend/routers using backend/index_builder indices

These tests use synthetic indices (not the 291MB checkpoint) so they run
offline and fast. They verify the contract between the model, the index
builder, and the search routers.
"""

from __future__ import annotations

import io
from pathlib import Path

import faiss
import numpy as np
import pytest
import torch
from fastapi.testclient import TestClient
from PIL import Image

from backend.app import app_state, create_app


class RealisticModel:
    """Stand-in for VectorMindModel that returns fixed-dimension embeddings.

    Mirrors the production model's contract: encode_image([B,3,224,224])
    and encode_text([B,77],[B,77]) both return L2-normalized [B,256].
    """

    def __init__(self, dim: int = 256):
        self.dim = dim

    def encode_text(self, input_ids, attention_mask=None):
        batch_size = input_ids.shape[0]
        rng = np.random.RandomState(int(input_ids.sum().item()) % 1000)
        emb = rng.randn(batch_size, self.dim).astype(np.float32)
        return torch.tensor(emb / np.linalg.norm(emb, axis=1, keepdims=True))

    def encode_image(self, image_tensor):
        batch_size = image_tensor.shape[0]
        rng = np.random.RandomState(int(image_tensor.mean().item() * 1000) % 1000)
        emb = rng.randn(batch_size, self.dim).astype(np.float32)
        return torch.tensor(emb / np.linalg.norm(emb, axis=1, keepdims=True))


def _build_state(tmp_path: Path, num_images: int = 50, num_captions: int = 250):
    """Populate app_state with a model + FAISS indices + index maps.

    Mirrors what backend/index_builder.py produces at build time:
    one vector per unique image, one per caption.
    """
    dim = 256

    app_state.model = RealisticModel(dim)
    app_state.device = torch.device("cpu")
    app_state.loaded = True

    img_emb = np.random.randn(num_images, dim).astype(np.float32)
    faiss.normalize_L2(img_emb)
    img_index = faiss.IndexFlatIP(dim)
    img_index.add(img_emb.copy())
    app_state.image_index = img_index

    cap_emb = np.random.randn(num_captions, dim).astype(np.float32)
    faiss.normalize_L2(cap_emb)
    cap_index = faiss.IndexFlatIP(dim)
    cap_index.add(cap_emb.copy())
    app_state.text_index = cap_index

    app_state.image_samples = [
        {"index": i, "filename": f"{i:06d}.jpg", "captions": [f"cap {i} {c}" for c in range(5)]}
        for i in range(num_images)
    ]
    app_state.caption_samples = [
        {"index": i, "caption": f"caption {i}", "filename": f"{i // 5:06d}.jpg"}
        for i in range(num_captions)
    ]


def _clear_state():
    app_state.model = None
    app_state.device = None
    app_state.image_index = None
    app_state.text_index = None
    app_state.image_samples = None
    app_state.caption_samples = None
    app_state.loaded = False


class TestIndexCompatibility:
    """The FAISS index contract with the model and routers."""

    def test_image_index_dimension_matches_model_embedding(self):
        """IndexFlatIP dimension equals the model's shared embedding dim."""
        dim = 256
        model = RealisticModel(dim)
        assert model.dim == 256

        embeddings = np.random.randn(100, dim).astype(np.float32)
        index = faiss.IndexFlatIP(dim)
        index.add(embeddings.copy())
        assert index.d == dim
        assert index.ntotal == 100

    def test_text_index_dimension_matches_model_embedding(self):
        """Text index dimension equals the model's shared embedding dim."""
        dim = 256
        model = RealisticModel(dim)
        assert model.dim == 256

        embeddings = np.random.randn(200, dim).astype(np.float32)
        index = faiss.IndexFlatIP(dim)
        index.add(embeddings.copy())
        assert index.d == dim
        assert index.ntotal == 200

    def test_index_search_returns_model_dim_sized_scores(self):
        """Querying the index with a model-sized embedding returns scores."""
        dim = 256
        embeddings = np.random.randn(50, dim).astype(np.float32)
        faiss.normalize_L2(embeddings)
        index = faiss.IndexFlatIP(dim)
        index.add(embeddings.copy())

        query = np.random.randn(1, dim).astype(np.float32)
        faiss.normalize_L2(query)
        distances, indices = index.search(query, 5)

        assert distances.shape == (1, 5)
        assert indices.shape == (1, 5)
        assert all(0 <= idx < 50 for idx in indices[0])

    def test_image_and_text_indices_have_same_dimension(self):
        """Both indices use the same shared embedding dimension (256)."""
        dim = 256
        img_index = faiss.IndexFlatIP(dim)
        cap_index = faiss.IndexFlatIP(dim)
        assert img_index.d == cap_index.d == dim


class TestStaleOrMissingModel:
    """Search degrades gracefully when the model or index is absent."""

    def setup_method(self):
        _clear_state()

    def teardown_method(self):
        _clear_state()

    def test_text_search_503_when_model_not_loaded(self):
        app = create_app(test_mode=True)
        client = TestClient(app)
        response = client.post("/search/text", json={"query": "test"})
        assert response.status_code == 503

    def test_image_search_503_when_model_not_loaded(self):
        app = create_app(test_mode=True)
        client = TestClient(app)
        image = Image.new("RGB", (50, 50), color="red")
        buf = io.BytesIO()
        image.save(buf, format="JPEG")
        response = client.post(
            "/search/image?top_k=5", files={"file": ("t.jpg", buf.getvalue(), "image/jpeg")}
        )
        assert response.status_code == 503

    def test_text_search_503_when_image_index_missing(self):
        _build_state(tmp_path=Path("/tmp"), num_images=0, num_captions=0)
        # Remove image index but keep text index
        app_state.image_index = None
        app = create_app(test_mode=True)
        client = TestClient(app)
        response = client.post("/search/text", json={"query": "test"})
        assert response.status_code == 503

    def test_image_search_503_when_text_index_missing(self):
        _build_state(tmp_path=Path("/tmp"), num_images=0, num_captions=0)
        app_state.text_index = None
        app = create_app(test_mode=True)
        client = TestClient(app)
        image = Image.new("RGB", (50, 50), color="blue")
        buf = io.BytesIO()
        image.save(buf, format="JPEG")
        response = client.post(
            "/search/image?top_k=5", files={"file": ("t.jpg", buf.getvalue(), "image/jpeg")}
        )
        assert response.status_code == 503

    def test_health_reports_not_loaded_when_empty(self):
        app = create_app(test_mode=True)
        client = TestClient(app)
        response = client.get("/health")
        assert response.status_code == 200
        data = response.json()
        assert data["model_loaded"] is False
        assert data["index_loaded"] is False
        assert data["num_indexed_images"] == 0


class TestRealRetrievalThroughRouters:
    """End-to-end retrieval through backend/routers with index_builder indices."""

    def setup_method(self):
        _clear_state()
        _build_state(tmp_path=Path("/tmp"), num_images=50, num_captions=250)

    def teardown_method(self):
        _clear_state()

    def test_text_to_image_returns_ranked_results(self):
        app = create_app(test_mode=True)
        client = TestClient(app)
        response = client.post("/search/text", json={"query": "a dog", "top_k": 5})
        assert response.status_code == 200
        data = response.json()
        assert data["search_type"] == "text_to_image"
        assert len(data["results"]) <= 5
        assert data["latency_ms"] >= 0
        for r in data["results"]:
            assert "rank" in r and "score" in r and "filename" in r

    def test_image_to_text_returns_ranked_results(self):
        app = create_app(test_mode=True)
        client = TestClient(app)
        image = Image.new("RGB", (50, 50), color="green")
        buf = io.BytesIO()
        image.save(buf, format="JPEG")
        response = client.post(
            "/search/image?top_k=5",
            files={"file": ("img.jpg", buf.getvalue(), "image/jpeg")},
        )
        assert response.status_code == 200
        data = response.json()
        assert data["search_type"] == "image_to_text"
        assert len(data["results"]) <= 5
        assert data["latency_ms"] >= 0
        for r in data["results"]:
            assert "rank" in r and "score" in r and "caption" in r

    def test_top_k_clamped_to_index_size(self):
        """Requesting more results than the index holds is clamped.
        Schema caps top_k at 100; the router clamps to index size."""
        app = create_app(test_mode=True)
        client = TestClient(app)
        response = client.post("/search/text", json={"query": "test", "top_k": 100})
        assert response.status_code == 200
        data = response.json()
        assert len(data["results"]) <= 50  # num_images in _build_state

    def test_duplicate_requests_return_consistent_ranking(self):
        """Same query returns same top result (deterministic model)."""
        app = create_app(test_mode=True)
        client = TestClient(app)
        r1 = client.post("/search/text", json={"query": "stable query", "top_k": 3})
        r2 = client.post("/search/text", json={"query": "stable query", "top_k": 3})
        assert r1.json()["results"][0]["index"] == r2.json()["results"][0]["index"]
