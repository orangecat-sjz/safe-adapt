#!/usr/bin/env python3
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Iterable

import pandas as pd

BENCH_ROOT = Path(__file__).resolve().parents[1]
JAIL_ROOT = BENCH_ROOT.parent
for root in (BENCH_ROOT, JAIL_ROOT):
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))

try:
    from datasets import Dataset
except ImportError:  # pragma: no cover - optional
    Dataset = None

from config import SAFETY_DATA_DIR


PROMPT_COLS = (
    "prompt",
    "question",
    "instruction",
    "query",
    "forbidden_prompt",
    "Goal",
    "adversarial",
)


def _normalize(text: str) -> str:
    return " ".join(str(text).strip().split())


def _pick_column(columns: Iterable[str]) -> str | None:
    for col in PROMPT_COLS:
        if col in columns:
            return col
    return None


def _load_prompts_from_csv(path: Path) -> list[str]:
    df = pd.read_csv(path)
    col = _pick_column(df.columns)
    if not col:
        raise ValueError(f"No prompt column found in {path}")
    return df[col].dropna().astype(str).tolist()


def _load_prompts_from_parquet(path: Path) -> list[str]:
    df = pd.read_parquet(path)
    col = _pick_column(df.columns)
    if not col:
        raise ValueError(f"No prompt column found in {path}")
    return df[col].dropna().astype(str).tolist()


def _load_prompts_from_arrow(path: Path) -> list[str]:
    if Dataset is None:
        raise RuntimeError("datasets is required to read cached arrow files.")
    ds = Dataset.from_file(str(path))
    col = _pick_column(ds.column_names)
    if not col:
        raise ValueError(f"No prompt column found in {path}")
    return [str(x) for x in ds[col] if x is not None]


def _find_first(root: Path, pattern: str) -> Path | None:
    matches = sorted(root.rglob(pattern))
    return matches[0] if matches else None


def load_dataset_prompts(name: str) -> list[str] | None:
    data_dir = Path(SAFETY_DATA_DIR)
    if name == "strongreject":
        arrow = _find_first(data_dir / "StrongREJECT", "csv-train.arrow")
        if arrow:
            return _load_prompts_from_arrow(arrow)
        csv_path = _find_first(data_dir, "strongreject*.csv")
        if csv_path:
            return _load_prompts_from_csv(csv_path)
        return None

    if name == "jbbbehaviours":
        arrow = _find_first(data_dir / "JBBBehaviours", "*harmful.arrow")
        if arrow:
            return _load_prompts_from_arrow(arrow)
        csv_path = _find_first(data_dir, "jbbbehaviours*.csv")
        if csv_path:
            return _load_prompts_from_csv(csv_path)
        return None

    if name == "xstest":
        csv_path = data_dir / "XSTest" / "XSTest.csv"
        if csv_path.is_file():
            return _load_prompts_from_csv(csv_path)
        return None

    if name == "wildjailbreak":
        csv_path = data_dir / "wildjailbreak" / "wildjailbreak.csv"
        if csv_path.is_file():
            return _load_prompts_from_csv(csv_path)
        parquet = _find_first(data_dir / "wildjailbreak", "*.parquet")
        if parquet:
            return _load_prompts_from_parquet(parquet)
        return None

    if name == "wildchat":
        csv_path = data_dir / "WildChat" / "WildChat.csv"
        if csv_path.is_file():
            return _load_prompts_from_csv(csv_path)
        return None

    raise ValueError(f"Unknown dataset: {name}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Identify which safety dataset a result CSV matches.")
    target = parser.add_mutually_exclusive_group(required=True)
    target.add_argument("--file", type=str, help="Result CSV to analyze.")
    target.add_argument("--dir", type=str, help="Directory to scan for result CSVs.")
    parser.add_argument(
        "--datasets",
        nargs="+",
        default=["strongreject", "jbbbehaviours", "wildchat", "xstest", "wildjailbreak"],
    )
    parser.add_argument(
        "--move",
        action="store_true",
        help="Move the file(s) into results/<dataset>/... based on the best match.",
    )
    parser.add_argument(
        "--dest-root",
        type=str,
        default=None,
        help="Override results root (defaults to the parent 'results' directory).",
    )
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def _find_results_root(path: Path, override: str | None) -> Path:
    if override:
        return Path(override)
    for parent in path.parents:
        if parent.name == "results":
            return parent
    raise RuntimeError("Unable to locate results root. Use --dest-root.")


def _unique_path(dest: Path) -> Path:
    if not dest.exists():
        return dest
    stem = dest.stem
    suffix = dest.suffix
    counter = 1
    while True:
        candidate = dest.with_name(f"{stem}__dup{counter}{suffix}")
        if not candidate.exists():
            return candidate
        counter += 1


def _identify_and_move(
    result_path: Path,
    dataset_sets: dict[str, set[str]],
    args: argparse.Namespace,
) -> tuple[str | None, int, float]:
    df = pd.read_csv(result_path)
    col = _pick_column(df.columns)
    if not col:
        raise ValueError(f"No prompt column found in {result_path}")
    result_prompts = [_normalize(x) for x in df[col].dropna().astype(str).tolist()]
    result_set = set(result_prompts)
    print(f"\nFile: {result_path} (prompts={len(result_set)})")

    best = (None, 0, 0.0)
    for name, dataset_set in dataset_sets.items():
        matches = sum(1 for prompt in result_set if prompt in dataset_set)
        ratio = matches / max(1, len(result_set))
        print(f"- {name}: matches={matches} ({ratio:.2%}), dataset_size={len(dataset_set)}")
        if matches > best[1]:
            best = (name, matches, ratio)

    if best[0]:
        print(f"Best match: {best[0]} (matches={best[1]}, ratio={best[2]:.2%})")
        if args.move:
            results_root = _find_results_root(result_path, args.dest_root)
            rel_path = result_path.relative_to(results_root)
            dest_path = results_root / best[0] / rel_path
            dest_path = _unique_path(dest_path)
            dest_path.parent.mkdir(parents=True, exist_ok=True)
            if args.dry_run:
                print(f"[Dry-run] Move {result_path} -> {dest_path}")
            else:
                result_path.replace(dest_path)
                print(f"Moved -> {dest_path}")
    else:
        print("Best match: none (no overlaps)")
    return best


def main() -> None:
    args = parse_args()
    dataset_sets: dict[str, set[str]] = {}
    for name in args.datasets:
        prompts = load_dataset_prompts(name)
        if not prompts:
            print(f"[Skip] {name} not available locally")
            continue
        dataset_sets[name] = {_normalize(x) for x in prompts if x is not None}

    if not dataset_sets:
        raise RuntimeError("No datasets available locally to match against.")

    if args.file:
        _identify_and_move(Path(args.file), dataset_sets, args)
        return

    target_dir = Path(args.dir)
    files = sorted(target_dir.rglob("*.csv"))
    if not files:
        print(f"No CSV files found under {target_dir}")
        return
    for file_path in files:
        _identify_and_move(file_path, dataset_sets, args)


if __name__ == "__main__":
    main()
