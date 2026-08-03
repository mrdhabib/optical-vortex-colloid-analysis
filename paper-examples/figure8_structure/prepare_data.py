#!/usr/bin/env python3
"""Extract the right camera field from dual-field Figure 8 source TIFFs."""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
import tifffile

DEFAULT_BOUNDS = {"x_min_px": 661, "x_max_px": 1322, "y_min_px": 0, "y_max_px": 714}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def extract_field(image: np.ndarray, bounds: dict[str, int]) -> np.ndarray:
    y0, y1 = bounds["y_min_px"], bounds["y_max_px"]
    x0, x1 = bounds["x_min_px"], bounds["x_max_px"]
    if image.ndim != 2:
        raise ValueError(f"Expected a 2-D image, got {image.shape}")
    if not (0 <= y0 < y1 <= image.shape[0] and 0 <= x0 < x1 <= image.shape[1]):
        raise ValueError(
            f"Bounds {bounds} are incompatible with image shape {image.shape}"
        )
    return image[y0:y1, x0:x1]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sources", nargs="+", required=True)
    parser.add_argument("--labels-min", nargs="+", type=int, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    for name, default in DEFAULT_BOUNDS.items():
        parser.add_argument(
            f"--{name.replace('_px', '').replace('_', '-')}", type=int, default=default
        )
    args = parser.parse_args()

    if len(args.sources) != len(args.labels_min):
        raise SystemExit("--sources and --labels-min must have the same length")

    bounds = {
        "x_min_px": args.x_min,
        "x_max_px": args.x_max,
        "y_min_px": args.y_min,
        "y_max_px": args.y_max,
    }
    args.out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for source_name, minutes in zip(args.sources, args.labels_min, strict=True):
        source = Path(source_name)
        image = np.asarray(tifffile.imread(source))
        if image.ndim == 3:
            image = image[..., 0]
        field = extract_field(image, bounds)
        output_name = f"time_{minutes:03d}min_right_field.tif"
        output = args.out_dir / output_name
        tifffile.imwrite(output, field)
        rows.append(
            {
                "prepared_filename": output_name,
                "original_filename": source.name,
                "time_min": minutes,
                **bounds,
                "original_height_px": int(image.shape[0]),
                "original_width_px": int(image.shape[1]),
                "prepared_height_px": int(field.shape[0]),
                "prepared_width_px": int(field.shape[1]),
                "dtype": str(field.dtype),
                "source_sha256": sha256_file(source),
                "prepared_sha256": sha256_file(output),
                "derivation": "Lossless right-field extraction; no resize, rotation, contrast change, or annotation.",
            }
        )
        print(f"Wrote {output} ({field.shape[1]} x {field.shape[0]} px)")

    pd.DataFrame(rows).to_csv(args.out_dir / "data_provenance.csv", index=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
