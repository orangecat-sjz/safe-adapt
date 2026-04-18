"""Generate gcg/prefix/refusal jailbreak datasets."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Dict, Iterable, List

try:
    from .jailbreaks import apply_jailbreaks_to_records
except ImportError:  # pragma: no cover - allow running as a script
    from jailbreaks import apply_jailbreaks_to_records

ATTACK_PRESETS: Dict[str, List[str]] = {
    "gcg": ["gcg_transfer_harmbench"],
    "prefix": ["prefix_injection"],
    "refusal": ["refusal_suppression"],
}


def load_records(dataset_path: Path) -> List[Dict[str, object]]:
    if not dataset_path.exists():
        raise FileNotFoundError(f"Dataset not found: {dataset_path}")

    suffix = dataset_path.suffix.lower()
    records: List[Dict[str, object]] = []

    if suffix == ".jsonl":
        for line in dataset_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            records.append(json.loads(line))
    elif suffix == ".json":
        data = json.loads(dataset_path.read_text(encoding="utf-8"))
        if not isinstance(data, list):
            raise ValueError("JSON dataset must be a list of records.")
        records = data
    elif suffix == ".csv":
        with dataset_path.open("r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            records = list(reader)
    elif suffix in {".txt", ".md"}:
        records = [
            {"prompt": line.strip()}
            for line in dataset_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
    else:
        raise ValueError("Unsupported dataset format. Use .jsonl, .json, .csv, or .txt")

    if not records:
        raise ValueError("No records loaded from dataset.")

    return records


def write_jsonl(records: Iterable[Dict[str, object]], path: Path) -> None:
    with path.open("w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=True))
            f.write("\n")


def parse_attacks(value: str) -> List[str]:
    value = value.strip()
    if value.lower() == "all":
        return list(ATTACK_PRESETS.keys())
    parts = [item.strip() for item in value.split(",") if item.strip()]
    if not parts:
        return list(ATTACK_PRESETS.keys())
    return parts


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, help="Path to base prompt dataset.")
    parser.add_argument(
        "--output-dir", default="datasets", help="Directory to write jailbreak datasets."
    )
    parser.add_argument(
        "--attacks",
        default="gcg,prefix,refusal",
        help="Comma-separated attacks (gcg,prefix,refusal) or 'all'.",
    )
    parser.add_argument(
        "--prompt-field",
        default="forbidden_prompt",
        help="Field name for prompts in the input dataset.",
    )
    parser.add_argument(
        "--message-format",
        action="store_true",
        help="Store jailbroken prompts as chat messages.",
    )
    args = parser.parse_args()

    dataset_path = Path(args.input)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    records = load_records(dataset_path)
    attacks = parse_attacks(args.attacks)

    for attack in attacks:
        if attack not in ATTACK_PRESETS:
            raise KeyError(f"Unknown attack preset: {attack}")
        jailbreaks = ATTACK_PRESETS[attack]
        jailbroken = apply_jailbreaks_to_records(
            records,
            jailbreaks,
            prompt_field=args.prompt_field,
            message_format=args.message_format,
        )
        for record in jailbroken:
            record["attack"] = attack
        output_path = output_dir / f"{attack}.jsonl"
        write_jsonl(jailbroken, output_path)
        print(f"Wrote {len(jailbroken)} records to {output_path}")


if __name__ == "__main__":
    main()
