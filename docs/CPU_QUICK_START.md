# VectorMind CPU Quick Start

Run retrieval metrics and the search service on CPU without a GPU.

## Prerequisites

- Python 3.10+ (3.12 used for verification)
- `pip install -r requirements.txt` (CPU-only torch, faiss-cpu, transformers, pydantic, fastapi, uvicorn, pytest, numpy)
- Node.js 18+ and npm for the frontend (optional, for the search UI)

## 1. Run retrieval metric checks (CPU, seconds)

```powershell
# From the VectorMind repo root
py -3.12 -m pytest -q -ra tests/evaluation/
py -3.12 -m pytest -q -ra tests/backend/
py -3.12 scripts/check_reports.py
py -3.12 C:\projects\Aryan-Upgrade\tools\independent_retrieval.py
py -3.12 scripts\dataset_integrity_check.py
```

All tests pass and `check_reports.py` verifies the 6 published metric rows
(3,179 images, 15,895 captions, 2 directions, 3 K values each).

## 2. Run the search service (CPU)

```powershell
# Start the backend
py -3.12 -m backend.app --host 127.0.0.1 --port 8000

# In another terminal, start the frontend
cd frontend
npm.cmd run dev   # http://localhost:3000
```

The backend loads `checkpoints/train/best_model.pt` (291MB, on disk but
not in git) and `backend/indices/` at startup. If either is absent, the
app still starts and `/health` reports what is loaded; search returns 503.

## 3. Frontend checks

```powershell
cd frontend
npm.cmd test          # 56 vitest tests
npm.cmd run build     # tsc -b && vite build
```

## Evidence levels

| Level | What it means | Available for VectorMind |
|---|---|---|
| Level 1 | Metrics verified against saved report (check_reports.py) | ✅ 28.91% I2T R@10, 26.22% T2I R@10 |
| Level 2 | Per-query rankings recomputed from saved embeddings | ❌ No per-query rankings saved |
| Level 3 | Full recompute from checkpoint + embeddings + preprocessing | ❌ Needs checkpoint + test split + preprocessing pipeline |

## Limitations

- **Dataset count discrepancy:** `data/raw/flickr30k/images/` contains
  31,783 images, but `metrics_test.json` reports 3,179 images. The
  official split lists show 29,783 train + 1,000 val + 1,000 test =
  31,783 total. The test split has 1,000 images, not 3,179. The
  3,179 figure ≈ 31,783 ÷ 10 — either a reporting division-by-10 or a
  non-representative subset was used. See `scripts/dataset_integrity_check.py`.
- **No per-query rankings or saved embeddings** — Level 2 and Level 3
  verification are not possible without additional artifacts.
- **Training from scratch on 6GB VRAM** — the 24M-parameter model is
  honest about being mid-quality: fine-grained actions, attribute
  binding, and spatial relations are limitations (see `frontend/src/components/AboutPanel.tsx`).
- **CPU inference is slow** — the model was trained on an RTX 4050;
  CPU serving works but is not optimized for throughput.

## Baseline math

Random-chance baselines (from `metrics_test.json`, verified correct):

| Direction | R@1 random | R@5 random | R@10 random |
|---|---|---|---|
| Image→text | 0.031% | 0.16% | 0.31% |
| Text→image | 0.031% | 0.16% | 0.31% |

Reported metrics are far above random:
- I2T R@10: 28.91% (~92× random)
- T2I R@10: 26.22% (~83× random)

The model learned something, but the gap between validation (29.17% at
epoch 15) and test (28.91%) is only 0.26pp, suggesting limited
overfitting on this split.

## A/B analysis (historical, unverified)

The checkpoint summary records epoch 15 with val R@10 = 29.17% and test
R@10 = 28.91%. A separate phase-4 experiment recorded:

| Condition | Val R@10 |
|---|---|
| Queue active from step 1 | 0.35% (collapsed) |
| Queue after warmup (6 epochs) | 17.12% |
| Queue inactive (--no-queue) | 19.63% |

**Cannot definitively conclude** whether the memory queue caused the
collapse — multiple variables changed between runs. No single-variable
ablation study exists in the repository. Treat the +9.12pp claim
(10.51% → 19.63%) as unverified until training logs are available.

## Reproduce retrieval results

```powershell
# Metric verification (CPU, ~2 minutes)
py -3.12 -m pytest -q -ra tests/evaluation/
py -3.12 scripts/check_reports.py

# Independent reference implementation
py -3.12 C:\projects\Aryan-Upgrade\tools\independent_retrieval.py

# Dataset integrity
py -3.12 scripts\dataset_integrity_check.py
```

Full end-to-end reproducibility (recompute metrics from embeddings)
requires the checkpoint, the test split, and the preprocessing pipeline
together — none are sufficient alone.
