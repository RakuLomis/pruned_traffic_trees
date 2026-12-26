from __future__ import annotations

import argparse
import json
from pathlib import Path

from utils.model_ready_cache import build_canonical_store, build_ready_store


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build a canonical encoded store and dynamic K model-ready NPZ caches."
    )
    parser.add_argument("--dataset-name", required=True)
    parser.add_argument("--root-path", type=Path, required=True)
    parser.add_argument("--view-manifest", type=Path, required=True)
    parser.add_argument("--cache-root", type=Path, required=True)
    parser.add_argument("--packets-per-flow", type=int, nargs="+", required=True)
    parser.add_argument("--selection-policy", default="first_n")
    parser.add_argument("--counter-mode", choices=["legacy_raw", "flow_relative_v2"], default="legacy_raw")
    parser.add_argument("--numerical-mode", choices=["legacy_bn", "presence_norm_v2"], default="legacy_bn")
    args = parser.parse_args()

    view = json.loads(args.view_manifest.read_text(encoding="utf-8"))
    split_root = args.root_path / "datasets_split" / args.dataset_name
    split_paths = {
        "train": split_root / "train_set.csv",
        "validation": split_root / "validation_set.csv",
        "test": split_root / "test_set.csv",
    }
    canonical = build_canonical_store(
        dataset_name=args.dataset_name,
        split_paths=split_paths,
        config_path=Path(view["field_config_path"]),
        vocab_path=Path(view["vocab_path"]),
        field_names=view["include_field_names"],
        label_names=view["include_label_names"],
        cache_root=args.cache_root,
        use_port=bool(view.get("fixed_training_contract", {}).get("use_port", True)),
        counter_mode=args.counter_mode,
    )
    print(f"[canonical] {canonical}")
    for packets_per_flow in args.packets_per_flow:
        ready = build_ready_store(
            canonical,
            packets_per_flow=packets_per_flow,
            selection_policy=args.selection_policy,
            numerical_mode=args.numerical_mode,
        )
        manifest = json.loads((ready / "manifest.json").read_text(encoding="utf-8"))
        sizes = {
            split: details["effective_rows"]
            for split, details in manifest["splits"].items()
        }
        print(f"[ready K={packets_per_flow}] {ready} rows={sizes}")


if __name__ == "__main__":
    main()
