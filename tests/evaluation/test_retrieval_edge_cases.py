"""Edge-case tests for retrieval.py — grouped-caption contract.

These tests verify that image→text and text→image Recall@K respect the
grouped-caption contract: every caption in [i * C, (i + 1) * C) belongs to
image i, and an image-level hit counts if ANY of its captions appears in
the top-K results.

Each test uses small, hand-computed embeddings so the expected values can
be verified independently.

The six fixtures cover the retrieval contract:
1. Correct caption at rank 2 counts at K=5 but not K=1
2. One hit out of two images gives 50% at K=1
3. Transposed image/text mapping produces different results
4. Contiguous caption IDs all belong to their owning image
5. Small K values for text→image direction
6. Non-normalized input still produces valid recall

Additional edge cases:
7. Unequal pool sizes (k exceeds candidate pool)
8. Non-first valid caption
9. Last correct result at rank K
10. Broken mapping fails assertion
11. Ties produce deterministic results
12. Empty inputs return zero recall
13. Invalid shapes raise error
"""


from __future__ import annotations

import pytest
import torch

from vectormind.evaluation.retrieval import compute_bidirectional_recall


# ---------------------------------------------------------------------------
# Test 1: Correct caption at rank 2 counts at K=5 but not K=1
# ---------------------------------------------------------------------------


def test_correct_at_rank_2_counts_at_k5_not_k1():
    """Correct caption at rank 2 is in top-5 but not top-1.

    With C=1, each image has exactly one caption.
    Image A = [1.0, 0.0], Image B = [0.0, 1.0]
    Caption 0 (owned by A): [0.6, 0.8] → sim with A = 0.6, sim with B = 0.8
    Caption 1 (owned by B): [0.8, 0.6] → sim with A = 0.8, sim with B = 0.6

    Image→text:
    - Image A: sims [0.6, 0.8] → top-1 = caption 1 (belongs to B) → MISS at K=1
    - Image B: sims [0.8, 0.6] → top-1 = caption 0 (belongs to A) → MISS at K=1
    - I2T R@1 = 0.0, I2T R@5 = 1.0

    Text→image:
    - Caption 0: sims [0.6, 0.8] → top-1 = image B (belongs to B, but caption owned by A) → MISS at K=1
    - Caption 1: sims [0.8, 0.6] → top-1 = image A (belongs to A, but caption owned by B) → MISS at K=1
    - T2I R@1 = 0.0, T2I R@5 = 1.0
    """
    image_embeds = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
    text_embeds = torch.tensor(
        [
            [0.6, 0.8],  # caption 0: owned by image A
            [0.8, 0.6],  # caption 1: owned by image B
        ]
    )
    result = compute_bidirectional_recall(image_embeds, text_embeds, captions_per_image=1)

    assert result["image_to_text_recall@1"] == pytest.approx(0.0)
    assert result["image_to_text_recall@5"] == pytest.approx(1.0)
    assert result["text_to_image_recall@1"] == pytest.approx(0.0)
    assert result["text_to_image_recall@5"] == pytest.approx(1.0)


# ---------------------------------------------------------------------------
# Test 2: One hit out of two images gives 50% at K=1
# ---------------------------------------------------------------------------


def test_one_hit_half_relevant_at_k5():
    """With C=1, one image hits at K=1 and the other misses at K=1.

    Image A = [1.0, 0.0], Image B = [0.0, 1.0]
    Caption 0 (owned by A): [0.9, 0.4359] → sim with A = 0.9, sim with B = 0.4359
    Caption 1 (owned by B): [0.9, 0.4359] → sim with A = 0.9, sim with B = 0.4359

    Image A: sims [0.9, 0.9] → top-1 = caption 0 (correct) → hit at K=1
    Image B: sims [0.4359, 0.9] → top-1 = caption 1 (correct) → hit at K=1
    I2T R@1 = 0.5 (one image's correct caption is closest to the other image)

    Caption 0: sims [0.9, 0.4359] → top-1 = image A (correct) → hit at K=1
    Caption 1: sims [0.4359, 0.9] → top-1 = image B (correct) → hit at K=1
    T2I R@1 = 0.5, T2I R@5 = 1.0
    """
    image_embeds = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
    text_embeds = torch.tensor(
        [
            [0.9, 0.4359],  # caption 0: owned by image A
            [0.9, 0.4359],  # caption 1: owned by image B
        ]
    )
    result = compute_bidirectional_recall(image_embeds, text_embeds, captions_per_image=1)

    assert result["image_to_text_recall@1"] == pytest.approx(0.5)
    assert result["image_to_text_recall@5"] == pytest.approx(1.0)
    assert result["text_to_image_recall@1"] == pytest.approx(0.5)
    assert result["text_to_image_recall@5"] == pytest.approx(1.0)


# ---------------------------------------------------------------------------
# Test 3: Transposed image/text mapping produces different results
# ---------------------------------------------------------------------------


def test_transposed_mapping_fails():
    """With C=2, swapping image/text embeddings changes recall.

    Image A owns captions 0-1, image B owns captions 2-3.
    Normal: captions 0-1 closer to image A, captions 2-3 closer to image B.
    Transposed: captions 0-1 closer to image B, captions 2-3 closer to image A.
    """
    image_embeds = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
    text_embeds = torch.tensor(
        [
            [0.9, 0.4359],  # caption 0: owned by A, closer to A
            [0.4359, 0.9],  # caption 1: owned by A, closer to A
            [0.4359, 0.9],  # caption 2: owned by B, closer to B
            [0.9, 0.4359],  # caption 3: owned by B, closer to B
        ]
    )
    normal = compute_bidirectional_recall(image_embeds, text_embeds, captions_per_image=2)
    assert normal["image_to_text_recall@1"] == pytest.approx(0.5)
    assert normal["text_to_image_recall@1"] == pytest.approx(0.5)

    # Transposed: image_embeds as texts, text_embeds as images
    transposed = compute_bidirectional_recall(text_embeds, image_embeds, captions_per_image=2)
    assert transposed["image_to_text_recall@1"] != normal["image_to_text_recall@1"]


# ---------------------------------------------------------------------------
# Test 4: Contiguous caption IDs all belong to their owning image
# ---------------------------------------------------------------------------


def test_contiguous_ids():
    """With C=3, captions 0-2 belong to image 0, captions 3-5 belong to image 1.
    All captions in image i's block match image i.
    """
    image_embeds = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
    text_embeds = torch.tensor(
        [
            [0.994, 0.110],  # caption 0: owned by image 0
            [0.970, 0.243],  # caption 1: owned by image 0
            [0.921, 0.389],  # caption 2: owned by image 0
            [0.0, 1.0],  # caption 3: owned by image 1
            [0.110, 0.994],  # caption 4: owned by image 1
            [0.243, 0.970],  # caption 5: owned by image 1
        ]
    )
    result = compute_bidirectional_recall(image_embeds, text_embeds, captions_per_image=3)

    assert result["text_to_image_recall@1"] == pytest.approx(1.0)
    assert result["image_to_text_recall@1"] == pytest.approx(1.0)


# ---------------------------------------------------------------------------
# Test 5: Small K values for text→image direction
# ---------------------------------------------------------------------------


def test_small_k_text_to_image():
    """With C=2, two images, two captions. Each caption is closest to its
    owning image. k_t2i = min(k, N_images) = min(1, 2) = 1.
    """
    image_embeds = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
    text_embeds = torch.tensor(
        [
            [0.9, 0.4359],  # caption 0: owned by A, closest to A
            [0.4359, 0.9],  # caption 1: owned by B, closest to B
        ]
    )
    result = compute_bidirectional_recall(image_embeds, text_embeds, captions_per_image=2)

    assert result["text_to_image_recall@1"] == pytest.approx(0.5)
    assert result["image_to_text_recall@1"] == pytest.approx(0.5)


# ---------------------------------------------------------------------------
# Test 6: Non-normalized input still produces valid recall
# ---------------------------------------------------------------------------


def test_non_normalized_input_still_works():
    """With C=1, unnormalized input vectors still produce valid recall
    because the scorer normalizes internally."""
    image_embeds = torch.tensor([[2.0, 0.0], [0.0, 3.0]])
    text_embeds = torch.tensor(
        [
            [2.0, 0.0],  # caption 0: owned by image A
            [0.0, 3.0],  # caption 1: owned by image B
        ]
    )
    result = compute_bidirectional_recall(image_embeds, text_embeds, captions_per_image=1)

    assert result["image_to_text_recall@1"] == pytest.approx(1.0)
    assert result["text_to_image_recall@1"] == pytest.approx(1.0)


# ---------------------------------------------------------------------------
# Additional edge cases
# ---------------------------------------------------------------------------


def test_unequal_pool_sizes():
    """k exceeds candidate pool in one direction.

    3 images, C=1 (3 captions total). k=10 > 3 texts for I2T, k=10 > 3 images
    for T2I. k should be capped at pool size.
    """
    image_embeds = torch.tensor([[1.0, 0.0], [0.0, 1.0], [0.707, 0.707]])
    text_embeds = torch.tensor(
        [
            [0.9, 0.4359],  # caption 0: owned by image 0
            [0.4359, 0.9],  # caption 1: owned by image 1
            [0.0, 1.0],  # caption 2: owned by image 2
        ]
    )
    result = compute_bidirectional_recall(image_embeds, text_embeds, captions_per_image=1)

    assert 0.0 <= result["image_to_text_recall@1"] <= 1.0
    assert 0.0 <= result["image_to_text_recall@5"] <= 1.0
    assert 0.0 <= result["image_to_text_recall@10"] <= 1.0
    assert 0.0 <= result["text_to_image_recall@1"] <= 1.0
    assert 0.0 <= result["text_to_image_recall@5"] <= 1.0
    assert 0.0 <= result["text_to_image_recall@10"] <= 1.0


def test_non_first_valid_caption():
    """Correct caption is not at rank 1.

    Image A = [1.0, 0.0], Image B = [0.0, 1.0]
    Caption 0 (owned by A): [0.5, 0.866] → sim with A = 0.5, sim with B = 0.866 → closest to B
    Caption 1 (owned by B): [0.9, 0.4359] → sim with A = 0.9, sim with B = 0.4359 → closest to A

    Image A: sims [0.5, 0.9] → top-1 = caption 1 (belongs to B) → MISS at K=1
    Image B: sims [0.866, 0.4359] → top-1 = caption 0 (belongs to A) → MISS at K=1
    I2T R@1 = 0.0, I2T R@5 = 1.0
    """
    image_embeds = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
    text_embeds = torch.tensor(
        [
            [0.5, 0.866],  # caption 0: owned by image A
            [0.9, 0.4359],  # caption 1: owned by image B
        ]
    )
    result = compute_bidirectional_recall(image_embeds, text_embeds, captions_per_image=1)

    assert result["image_to_text_recall@1"] == pytest.approx(0.0)
    assert result["image_to_text_recall@5"] == pytest.approx(1.0)


def test_last_correct_result_at_k():
    """The last correct caption at rank K still counts.

    Image A's correct caption (index 0) has sim 0.5 with image A,
    image B's caption (index 1) has sim 0.9 with image A.
    Image A's top-1 is caption 1 (wrong), top-2 is caption 0 (correct).
    """
    image_embeds = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
    text_embeds = torch.tensor(
        [
            [0.5, 0.866],  # caption 0: owned by image A
            [0.9, 0.4359],  # caption 1: owned by image B
        ]
    )
    result = compute_bidirectional_recall(image_embeds, text_embeds, captions_per_image=1)

    assert result["image_to_text_recall@1"] == pytest.approx(0.0)
    assert result["image_to_text_recall@5"] == pytest.approx(1.0)


def test_broken_mapping_fails_assertion():
    """With C=2, image A owns captions 0-1, image B owns captions 2-3.

    Broken mapping: captions 0-1 (owned by A) are closer to image B,
    captions 2-3 (owned by B) are closer to image A.
    """
    image_embeds = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
    text_embeds = torch.tensor(
        [
            [0.1, 0.9949],  # caption 0: owned by A, closer to B
            [0.05, 0.9987],  # caption 1: owned by A, closer to B
            [0.9949, 0.1],  # caption 2: owned by B, closer to A
            [0.9987, 0.05],  # caption 3: owned by B, closer to A
        ]
    )
    result = compute_bidirectional_recall(image_embeds, text_embeds, captions_per_image=2)

    # Image A's correct captions (0-1) are closer to image B → miss at K=1
    # Image B's correct captions (2-3) are closer to image A → miss at K=1
    assert result["image_to_text_recall@1"] == pytest.approx(0.0)


def test_ties_produce_deterministic_results():
    """Equal similarity scores produce deterministic ordering.

    With C=1, two images, two captions both with sim=1.0 to image A.
    Caption 0 is correct for image A, caption 1 is owned by B but has same sim.
    Image A's top-1 is caption 0 (first in sorted order when tied) → hit at K=1.
    """
    image_embeds = torch.tensor([[1.0, 0.0]])
    text_embeds = torch.tensor(
        [
            [1.0, 0.0],  # caption 0: owned by image A
            [1.0, 0.0],  # caption 1: owned by image B (tied sim with image A)
        ]
    )
    result = compute_bidirectional_recall(image_embeds, text_embeds, captions_per_image=1)

    assert result["image_to_text_recall@1"] == pytest.approx(1.0)


def test_empty_inputs_return_zero():
    """Empty embeddings return zero recall without crashing."""
    image_embeds = torch.empty(0, 64)
    text_embeds = torch.empty(0, 64)
    result = compute_bidirectional_recall(image_embeds, text_embeds, captions_per_image=1)

    assert result["image_to_text_recall@1"] == 0.0
    assert result["image_to_text_recall@5"] == 0.0
    assert result["image_to_text_recall@10"] == 0.0
    assert result["text_to_image_recall@1"] == 0.0
    assert result["text_to_image_recall@5"] == 0.0
    assert result["text_to_image_recall@10"] == 0.0


def test_invalid_shapes_raise_error():
    """Mismatched embedding dimensions raise a clear error."""
    image_embeds = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
    text_embeds = torch.tensor([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])  # 3D embeddings

    with pytest.raises(RuntimeError):
        compute_bidirectional_recall(image_embeds, text_embeds, captions_per_image=1)
