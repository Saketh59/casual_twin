"""CLI runner for Module 2: Data Acquisition, Inspection, and Persistence."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from causaltwin.datasets import (
    acquire_ai4i_2020,
    acquire_hydraulic_447,
    acquire_tep_classic,
    load_ai4i_2020,
    load_hydraulic_447,
    load_tep_classic,
    persist_processed_bundle,
)


def main() -> None:
    print("=== CausalTwin Module 2: Data Acquisition & Preprocessing ===\n")

    acquire_ai4i_2020()
    acquire_tep_classic()
    acquire_hydraulic_447()

    loaders = [
        ("ai4i_2020", load_ai4i_2020),
        ("tep_benchmark", load_tep_classic),
        ("uci_hydraulic_447", load_hydraulic_447),
    ]

    for dataset_id, loader_fn in loaders:
        bundle = loader_fn()
        out_dir = persist_processed_bundle(bundle)
        qr = bundle.quality_report
        print(
            f"[{dataset_id} | origin={bundle.data_origin_type}] "
            f"rows={qr.row_count:,}, cols={qr.column_count}, "
            f"missing={qr.total_missing_values}, duplicates={qr.duplicate_row_count}, "
            f"monotonic_ordered={qr.is_monotonic_ordered}, "
            f"sampling_sec={qr.sampling_interval_seconds}"
        )
        print(f"  Targets: {qr.target_summary}")
        print(f"  Saved processed bundle -> {out_dir}\n")


if __name__ == "__main__":
    main()
