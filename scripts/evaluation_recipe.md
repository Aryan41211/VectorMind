# VectorMind Evaluation Recipe

**Separate recipe for evaluating trained weights with owner-supplied,
authorized local weights and data only.** This is distinct from the
read-only report checker (`scripts/check_reports.py`), which validates
already-saved metrics without loading any model.

No training or large inference is performed by this recipe. It documents
the exact CLI, versions, preprocessing, checkpoint, split, candidate
size, seed, evaluation batch and output directory so an owner can
reproduce the published numbers on authorized local weights.

---

## Prerequisites (check before loading any weights)

| Check | Command | Expected |
|---|---|---|
| Python | `python --version` | 3.12.x |
| PyTorch (CPU) | `python -c "import torch; print(torch.__version__)"` | ≥2.1 |
| FAISS | `python -c "import faiss; print(faiss.__version__)"` | ≥1.7 |
| numpy | `python -c "import numpy; print(numpy.__version__)"` | ≥1.24 |
| Project installed | `pip install -e .` (from repo root) | no errors |
| Checkpoint file | `ls checkpoints/train/best_model.pt` | exists |
| Flickr30k test split | `ls data/flickr30k/test/` | images + captions |

**Do not load untrusted weights.** Verify the checkpoint provenance
against `checkpoints/checkpoint_metadata.json` before evaluating.

---

## Exact evaluation command

```bash
# From the repo root:
python scripts/generate_reports.py \
  --checkpoint checkpoints/train/best_model.pt \
  --split test \
  --output-dir reports/validation_run \
  --device cpu \
  --batch-size 128
```

| Argument | Value | Notes |
|---|---|---|
| `--checkpoint` | `checkpoints/train/best_model.pt` | Owner-supplied, authorized weights only |
| `--split` | `test` | Held-out test split (never training data) |
| `--output-dir` | `reports/validation_run` | New directory; never overwrites `reports/metrics_test.json` |
| `--device` | `cpu` | CPU-only evaluation; no GPU assumption |
| `--batch-size` | `128` | Fits in 6GB VRAM if GPU is available; harmless on CPU |

**Outputs** (written to `--output-dir`):
- `metrics_test.json` — full metrics schema
- `RESULTS.md` — human-readable table
- `embedding_health.json` — collapse/separation diagnostics

---

## What this recipe does NOT do

- No training
- No downloading of models or datasets
- No loading of untrusted or unverified weights
- No modification of existing `reports/` files
- No public network access required (set `HF_HUB_OFFLINE=1`)

---

## If protected data are missing

Demonstrate the checker on clearly invented fixtures:

```bash
# Windows PowerShell:
python scripts/check_reports.py --metrics fixtures/invented_metrics.json --results fixtures/invented_results.md

# Linux/macOS CI:
python scripts/check_reports.py \
  --metrics reports/metrics_test.json \
  --results reports/RESULTS.md
```

Create `fixtures/invented_metrics.json` with a deliberate mismatch (e.g.,
`image_to_text_recall.@10.measured = 0.999` while `RESULTS.md` says 28.91%)
to verify the checker exits nonzero.

---

## Offline default

Always default to the small offline path:
1. Run `scripts/check_reports.py` against existing `reports/` files
2. Only if the owner supplies authorized weights and data, run the
   evaluation recipe above
3. Compare the two outputs side by side

---

## What remains unverified

- The trained result was **not** independently rerun in this task
  (requires owner-supplied weights and the Flickr30k test split)
- Any discrepancy between a fresh run and `reports/metrics_test.json`
  would need investigation before publication
