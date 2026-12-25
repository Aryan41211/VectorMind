"""Offline report checker for VectorMind.

Reads the saved metrics schema (reports/metrics_test.json),
validates required rows, finite [0,1] fractions where appropriate,
counts, direction, k and units, and compares rounded values with the
published table (reports/RESULTS.md).

A missing model checkpoint does NOT prevent arithmetic checks on saved
results — this script only reads JSON and Markdown files.

Usage:
    python scripts/check_reports.py [--metrics reports/metrics_test.json] [--results reports/RESULTS.md]

Exit codes:
    0 — all checks passed
    1 — genuine contradiction found
    2 — input file missing or unreadable
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from pathlib import Path


def load_json(path: Path) -> dict:
    try:
        with path.open() as f:
            return json.load(f)
    except FileNotFoundError:
        print(f"MISSING: {path}", file=sys.stderr)
        sys.exit(2)
    except json.JSONDecodeError as e:
        print(f"INVALID JSON: {path}: {e}", file=sys.stderr)
        sys.exit(2)


def check_finite_unit(name: str, value, errors: list[str]) -> None:
    """A metric that should be a finite fraction in [0, 1] must be so."""
    if isinstance(value, bool):
        errors.append(f"{name}: boolean where number expected ({value})")
        return
    if not isinstance(value, (int, float)):
        errors.append(f"{name}: not a number ({type(value).__name__})")
        return
    if not math.isfinite(value):
        errors.append(f"{name}: not finite ({value})")
        return
    if value < 0.0 or value > 1.0:
        errors.append(f"{name}: outside [0,1] ({value})")


def check_recall_nondecreasing(
    metrics: dict, direction_key: str, errors: list[str]
) -> None:
    """Recall@K for the same split/direction must be nondecreasing in K."""
    block = metrics.get(direction_key, {})
    if not block:
        errors.append(f"{direction_key}: missing recall block")
        return

    prev_k = 0
    prev_val = 0.0
    for k in (1, 5, 10):
        key = f"@{k}"
        if key not in block:
            errors.append(f"{direction_key}: missing {key}")
            continue
        entry = block[key]
        if not isinstance(entry, dict):
            errors.append(f"{direction_key}{key}: not an object")
            continue
        measured = entry.get("measured")
        if measured is None:
            errors.append(f"{direction_key}{key}: missing 'measured'")
            continue
        check_finite_unit(f"{direction_key}{key}.measured", measured, errors)
        if measured < prev_val - 1e-9:
            errors.append(
                f"{direction_key}: recall decreased from k={prev_k} ({prev_val}) to k={k} ({measured})"
            )
        prev_k = k
        prev_val = measured


def check_counts(metrics: dict, errors: list[str]) -> None:
    """Counts must be positive integers and internally consistent."""
    num_images = metrics.get("num_images")
    num_captions = metrics.get("num_captions")
    if num_images is not None:
        if not isinstance(num_images, int) or isinstance(num_images, bool):
            errors.append(f"num_images: not an integer ({num_images})")
        elif num_images <= 0:
            errors.append(f"num_images: not positive ({num_images})")
    if num_captions is not None:
        if not isinstance(num_captions, int) or isinstance(num_captions, bool):
            errors.append(f"num_captions: not an integer ({num_captions})")
        elif num_captions <= 0:
            errors.append(f"num_captions: not positive ({num_captions})")
    if num_images and num_captions:
        expected = num_images * 5  # 5 captions per image
        if num_captions != expected:
            errors.append(
                f"caption count {num_captions} != images {num_images} x 5 = {expected}"
            )


def check_health(metrics: dict, errors: list[str]) -> None:
    """Embedding health block must have valid fields."""
    health = metrics.get("embedding_health")
    if not health:
        errors.append("embedding_health: missing block")
        return
    for key in ("separation", "matched_similarity", "unmatched_similarity"):
        check_finite_unit(f"embedding_health.{key}", health.get(key), errors)
    if health.get("collapsed") is not None and not isinstance(
        health.get("collapsed"), bool
    ):
        errors.append("embedding_health.collapsed: not a boolean")
    if health.get("grade") not in (None, "HEALTHY", "ANISOTROPIC", "COLLAPSED"):
        errors.append(f"embedding_health.grade: unexpected value ({health.get('grade')})")


def parse_results_table(path: Path) -> dict[str, dict[int, float]]:
    """Parse the Recall@K table from RESULTS.md.

    Returns {direction: {k: measured_percent}} where direction is
    "image_to_text_recall" or "text_to_image_recall".
    """
    text = path.read_text()
    # Only compare against the "Test split" table — metrics_test.json is test data.
    test_split_marker = "### Test split"
    idx = text.find(test_split_marker)
    if idx >= 0:
        text = text[idx:]
    result: dict[str, dict[int, float]] = {}
    # Match table rows like: | image → text | 10 | 28.91% | 0.314% | 92× |
    for m in re.finditer(
        r"\|\s*(image.*?text|text.*?image)\s*\|\s*(\d+)\s*\|\s*([\d.]+)%\s*\|",
        text,
    ):
        label = m.group(1)
        if label.startswith("image"):
            direction = "image_to_text_recall"
        else:
            direction = "text_to_image_recall"
        k = int(m.group(2))
        measured = float(m.group(3))
        result.setdefault(direction, {})[k] = measured
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Check VectorMind report consistency")
    parser.add_argument(
        "--metrics", default="reports/metrics_test.json", help="Path to metrics JSON"
    )
    parser.add_argument(
        "--results", default="reports/RESULTS.md", help="Path to RESULTS.md"
    )
    args = parser.parse_args()

    metrics_path = Path(args.metrics)
    results_path = Path(args.results)

    errors: list[str] = []

    if not metrics_path.exists():
        print(f"MISSING: {metrics_path}", file=sys.stderr)
        sys.exit(2)
    if not results_path.exists():
        print(f"MISSING: {results_path}", file=sys.stderr)
        sys.exit(2)

    metrics = load_json(metrics_path)

    # Structural checks
    check_counts(metrics, errors)
    check_health(metrics, errors)

    # Directional checks
    for direction_key in ("image_to_text_recall", "text_to_image_recall"):
        check_recall_nondecreasing(metrics, direction_key, errors)

    # Compare with published table
    published = parse_results_table(results_path)
    for direction, ks in published.items():
        block = metrics.get(direction, {})
        for k, published_pct in ks.items():
            key = f"@{k}"
            if key not in block:
                errors.append(
                    f"published {direction} k={k} missing from metrics JSON"
                )
                continue
            measured = block[key].get("measured")
            if measured is None:
                continue
            measured_pct = round(measured * 100, 2)
            if abs(measured_pct - published_pct) > 0.01:
                errors.append(
                    f"{direction} k={k}: JSON {measured_pct}% != published {published_pct}%"
                )

    if errors:
        print(f"REPORT CHECK FAILED: {len(errors)} contradiction(s)", file=sys.stderr)
        for e in errors:
            print(f"  - {e}", file=sys.stderr)
        sys.exit(1)

    print(
        f"REPORT CHECK PASSED: {metrics.get('num_images', '?')} images, "
        f"{metrics.get('num_captions', '?')} captions, "
        f"{sum(len(v) for v in published.values())} published rows verified "
        f"across {len(published)} directions."
    )


if __name__ == "__main__":
    main()
