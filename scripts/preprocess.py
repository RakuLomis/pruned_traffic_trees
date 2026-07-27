from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from ptt.config import apply_overrides, load_config
from ptt.preprocessing import run_preprocessing_v2


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Convert PCAP files into flow-stratified PTT CSV splits.")
    parser.add_argument("--config", default="configs/preprocess.yaml", help="Path to a YAML configuration.")
    parser.add_argument("--set", dest="overrides", action="append", default=[], metavar="KEY=VALUE")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    settings = apply_overrides(load_config(args.config), args.overrides)
    run_preprocessing_v2(settings)


if __name__ == "__main__":
    main()
