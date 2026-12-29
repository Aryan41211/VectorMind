# VectorMind Model and Feature Pipeline (vm-3 record)

This document records the actual model architecture and feature pipeline
used by the VectorMind search service, as verified against the source
code in this checkout. It is a reference record, not a claim about
training results.

## Model

**Name:** VectorMind dual-encoder (from scratch, no pretrained weights)

**Location:** `src/vectormind/models/vectormind_model.py`

**Architecture:** Two independently swappable towers + shared projection
heads, assembled into one `nn.Module`.

| Component | Implementation | Config | Output |
|---|---|---|---|
| Image encoder | ResNet-18-style CNN | `configs/model.yaml` `image_encoder` | `[B, 512]` features |
| Text encoder | 6-layer Transformer encoder | `configs/model.yaml` `text_encoder` | `[B, 256]` features |
| Image projection head | Linear -> shared dim | `configs/model.yaml` `embedding.shared_dim` | `[B, 256]` |
| Text projection head | Linear -> shared dim | `configs/model.yaml` `embedding.shared_dim` | `[B, 256]` |
| Temperature | Learnable scalar, log-space | `INITIAL_LOG_TEMPERATURE = log(1/0.07)` | scalar |
| Max logit scale | Clamped at 100.0 | `DEFAULT_MAX_LOGIT_SCALE = 100.0` | ceiling |

**Shared embedding dimension:** 256 (both towers project to the same
256-dimensional space, enabling cosine/inner-product similarity across
modalities).

**Tokenizer:** `bert-base-uncased` (used for preprocessing only; no
pretrained embeddings or weights are loaded).

**Input shapes:**
- `encode_image()`: `[B, 3, 224, 224]`
- `encode_text()`: token IDs `[B, 77]`, attention mask `[B, 77]` (optional)

**Output:** L2-normalized `[B, 256]` embeddings in the shared space.

**Training hardware:** RTX 4050 laptop GPU, 6GB VRAM. Mixed precision
AMP default. Batch size 128 (profiled max under AMP was 256; 128 leaves
headroom for validation + memory queue).

## Feature pipeline (serving)

**Entry point:** `backend/app.py` — FastAPI app, model + FAISS index
loaded once at startup in the lifespan context.

**Image search (POST /search/image):**
1. Uploaded image validated (content type, size, decodable as RGB).
2. Preprocessed with `get_eval_transforms()` from `configs/data.yaml`
   (Resize 256, CenterCrop 224, ToTensor, ImageNet normalize) — same
   pipeline used at training time and index build time.
3. Image encoder produces `[1, 256]` embedding, L2-normalized.
4. FAISS `IndexFlatIP` over caption embeddings (`text_index.faiss`)
   searched for top-k captions.
5. Results resolved through `caption_samples.json` index map.

**Text search (POST /search/text):**
1. Query tokenized with `bert-base-uncased`, padding/truncation from
   `configs/serving.yaml` tokenizer section.
2. Text encoder produces `[1, 256]` embedding, L2-normalized.
3. FAISS `IndexFlatIP` over unique-image embeddings (`image_index.faiss`)
   searched for top-k images.
4. Results resolved through `image_samples.json` index map.

**Index construction:** `backend/index_builder.py` builds separate
FAISS indices:
- Image index: one vector per unique image (5 caption rows per image
  are deduplicated — see `deduplicate_image_embeddings`).
- Text index: one vector per caption.
- Both saved as `IndexFlatIP` with L2-normalized vectors.

**Startup degradation:** If the checkpoint or index directory is missing,
the app still starts; `/health` reports what is loaded, and search
endpoints return 503. No crash-looping.

**Checkpoint path (config):** `checkpoints/train/best_model.pt` (291MB,
present on disk but not in git — see `scripts/dataset_integrity_check.py`
for read-only verification).

**Index path (config):** `backend/indices/` — contains
`image_index.faiss` (31,783 vectors, split "all"),
`text_index.faiss` (158,915 vectors, split "all"),
`index_metadata.json`, `image_samples.json`, `caption_samples.json`.

## Verification

- `tests/backend/test_retrieval_compatibility.py` (vm-3): 13 tests
  covering index dimension compatibility, stale/missing model 503
  handling, and real retrieval through the routers.
- `tests/backend/` full suite: 156 tests pass.
- `tests/evaluation/` full suite: 53 tests pass.
- `scripts/check_reports.py`: passes (3,179 images, 15,895 captions
  in published metrics; see dataset integrity checker for the
  31,783-on-disk vs 1,000-test-split discrepancy).
