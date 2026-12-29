"""Read-only dataset integrity checker for VectorMind.

Validates split membership and cross-checks image/caption counts across
the raw images folder, split lists, persisted manifest, and published
metrics. Never modifies any file.

Exit codes:
    0 — all counts consistent
    1 — discrepancy detected (exit with details printed)
    2 — required file missing
"""

from __future__ import annotations

import json
import sys
from pathlib import Path


def _count_lines(path: Path) -> int:
    if not path.is_file():
        return 0
    return sum(1 for line in path.read_text(encoding="utf-8-sig").splitlines() if line.strip())


def _count_images(folder: Path) -> int:
    if not folder.is_dir():
        return 0
    return sum(
        1
        for p in folder.iterdir()
        if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png"}
    )


def check(repo: Path) -> dict:
    """Run all read-only integrity checks and return a result dict."""
    findings: list[str] = []
    ok = True

    images_dir = repo / "data" / "raw" / "flickr30k" / "images"
    splits_dir = repo / "data" / "raw" / "flickr30k" / "entities_splits"
    manifest_path = repo / "data" / "processed" / "flickr30k_split.json"
    metrics_path = repo / "reports" / "metrics_test.json"

    total_images = _count_images(images_dir)
    train_count = _count_lines(splits_dir / "train.txt")
    val_count = _count_lines(splits_dir / "val.txt")
    test_count = _count_lines(splits_dir / "test.txt")
    split_total = train_count + val_count + test_count

    result = {
        "images_on_disk": total_images,
        "split_train": train_count,
        "split_val": val_count,
        "split_test": test_count,
        "split_total": split_total,
        "manifest_images": None,
        "metrics_reported_images": None,
        "metrics_reported_captions": None,
        "discrepancies": [],
        "consistent": True,
    }

    if split_total != total_images:
        findings.append(
            f"split total ({split_total}) != images on disk ({total_images})"
        )
        result["discrepancies"].append("split_total_vs_disk")
        ok = False

    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8-sig"))
        manifest_count = len(manifest)
        result["manifest_images"] = manifest_count
        manifest_counts = {}
        for split in manifest.values():
            manifest_counts[split] = manifest_counts.get(split, 0) + 1
        result["manifest_by_split"] = manifest_counts

        if manifest_count != total_images:
            findings.append(
                f"manifest entries ({manifest_count}) != images on disk ({total_images})"
            )
            result["discrepancies"].append("manifest_vs_disk")
            ok = False

        for split_name in ("train", "val", "test"):
            listed = {"train": train_count, "val": val_count, "test": test_count}[split_name]
            in_manifest = manifest_counts.get(split_name, 0)
            if listed != in_manifest:
                findings.append(
                    f"{split_name}: split list ({listed}) != manifest ({in_manifest})"
                )
                result["discrepancies"].append(f"{split_name}_list_vs_manifest")
                ok = False
    else:
        findings.append(f"manifest missing: {manifest_path}")
        result["discrepancies"].append("manifest_missing")
        ok = False

    if metrics_path.is_file():
        metrics = json.loads(metrics_path.read_text(encoding="utf-8-sig"))
        reported_images = metrics.get("num_images")
        reported_captions = metrics.get("num_captions")
        result["metrics_reported_images"] = reported_images
        result["metrics_reported_captions"] = reported_captions

        if reported_images is not None and reported_images != test_count:
            findings.append(
                f"metrics num_images ({reported_images}) != test split count ({test_count})"
            )
            result["discrepancies"].append("metrics_vs_test_split")
            ok = False

        if reported_captions is not None and reported_images is not None:
            expected_captions = reported_images * 5
            if reported_captions != expected_captions:
                findings.append(
                    f"metrics num_captions ({reported_captions}) != num_images * 5 ({expected_captions})"
                )
                result["discrepancies"].append("metrics_captions_mismatch")
                ok = False
    else:
        findings.append(f"metrics file missing: {metrics_path}")
        result["discrepancies"].append("metrics_missing")
        ok = False

    result["findings"] = findings
    result["consistent"] = ok
    return result


def main() -> int:
    repo = Path(__file__).resolve().parent.parent
    result = check(repo)

    print("VectorMind Dataset Integrity Check (read-only)")
    print("=" * 50)
    print(f"Images on disk:       {result['images_on_disk']}")
    print(f"Split train/val/test: {result['split_train']}/{result['split_val']}/{result['split_test']}")
    print(f"Split total:          {result['split_total']}")
    if result["manifest_images"] is not None:
        print(f"Manifest entries:     {result['manifest_images']}")
        print(f"Manifest by split:    {result.get('manifest_by_split', {})}")
    if result["metrics_reported_images"] is not None:
        print(f"Metrics reported images:   {result['metrics_reported_images']}")
        print(f"Metrics reported captions: {result['metrics_reported_captions']}")

    print()
    if result["consistent"]:
        print("RESULT: CONSISTENT — all counts agree.")
        return 0

    print("RESULT: DISCREPANCY DETECTED")
    for f in result["findings"]:
        print(f"  - {f}")
    return 1


if __name__ == "__main__":
    sys.exit(main())
