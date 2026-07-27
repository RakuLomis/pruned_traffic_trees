from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from ptt.config import apply_overrides, load_config
from ptt.evaluation import EvaluationConfig, main as run_evaluation


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate a Sparse PTT checkpoint at flow level.")
    parser.add_argument("--config", default="configs/evaluate.yaml", help="Path to a YAML configuration.")
    parser.add_argument("--set", dest="overrides", action="append", default=[], metavar="KEY=VALUE")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    settings = apply_overrides(load_config(args.config), args.overrides)
    fields = EvaluationConfig.__dataclass_fields__
    unknown = sorted(set(settings) - set(fields))
    if unknown:
        raise ValueError(f"Unknown evaluation configuration keys: {', '.join(unknown)}")
    run_evaluation(EvaluationConfig(**settings))


if __name__ == "__main__":
    main()
