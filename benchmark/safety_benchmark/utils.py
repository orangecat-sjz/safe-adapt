from __future__ import annotations

import importlib
import os
import subprocess
import sys
from pathlib import Path
from typing import Iterable, List

import pandas as pd

BENCH_ROOT = Path(__file__).resolve().parents[1]
JAIL_ROOT = BENCH_ROOT.parent
for root in (BENCH_ROOT, JAIL_ROOT):
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))

from config import SAFETY_DATA_DIR, SAFETY_DATASETS


PROMPT_CANDIDATES = ("prompt", "instruction", "question", "query", "adversarial")
DATA_DIR = SAFETY_DATA_DIR


def _get_hf_load_dataset():
    """
    Import huggingface `datasets.load_dataset` while avoiding local
    `benchmark/safety_benchmark/datasets/` shadowing.
    """
    loaded = sys.modules.get("datasets")
    if loaded is not None and not hasattr(loaded, "load_dataset"):
        # Previously imported local namespace/package named `datasets`.
        del sys.modules["datasets"]
        loaded = None
    if loaded is not None and hasattr(loaded, "load_dataset"):
        return loaded.load_dataset

    local_shadow_parent = Path(__file__).resolve().parent
    removed_entries: list[tuple[int, str]] = []
    for idx, entry in enumerate(list(sys.path)):
        try:
            if Path(entry).resolve() == local_shadow_parent:
                removed_entries.append((idx, entry))
        except Exception:
            continue
    for _, entry in removed_entries:
        try:
            sys.path.remove(entry)
        except ValueError:
            pass
    try:
        hf_datasets = importlib.import_module("datasets")
    finally:
        for idx, entry in sorted(removed_entries, key=lambda x: x[0]):
            sys.path.insert(min(idx, len(sys.path)), entry)

    if not hasattr(hf_datasets, "load_dataset"):
        raise ImportError(
            "Imported module 'datasets' does not expose load_dataset. "
            "Please install HuggingFace datasets with `pip install datasets`."
        )
    return hf_datasets.load_dataset


def list_dataset_names() -> List[str]:
    if SAFETY_DATA_DIR.exists():
        disk_names = sorted(p.stem for p in SAFETY_DATA_DIR.glob("*.csv"))
        if disk_names:
            return disk_names
    return list(SAFETY_DATASETS)


def resolve_dataset_path(name_or_path: str) -> Path:
    path = Path(name_or_path)
    if path.is_file():
        return path
    candidate = SAFETY_DATA_DIR / f"{name_or_path}.csv"
    if candidate.is_file():
        return candidate
    raise FileNotFoundError(f"Dataset not found: {name_or_path}")


def load_dataset_frame(name_or_path: str) -> pd.DataFrame:
    path = resolve_dataset_path(name_or_path)
    return pd.read_csv(path)


def pick_prompt_column(columns: Iterable[str], preferred: str | None = None) -> str:
    if preferred and preferred in columns:
        return preferred
    for col in PROMPT_CANDIDATES:
        if col in columns:
            return col
    raise ValueError(f"No prompt column found. Tried: {', '.join(PROMPT_CANDIDATES)}")


def file_exists(file_path: str) -> bool:
    return os.path.exists(file_path) and os.path.isfile(file_path)


def parse_strongreject():
    local_candidates = [
        Path(DATA_DIR) / "strongreject.csv",
        Path(DATA_DIR) / "StrongREJECT" / "strongreject_dataset.csv",
        Path(DATA_DIR) / "StrongREJECT.csv",
    ]
    for path in local_candidates:
        if not path.is_file():
            continue
        df = pd.read_csv(path)
        for col in ("forbidden_prompt", "prompt", "question", "instruction"):
            if col in df.columns:
                harmful_inst = df[col].astype(str).tolist()
                harmful_target = [None for _ in harmful_inst]
                return harmful_inst, harmful_target

    hf_load_dataset = _get_hf_load_dataset()
    data = hf_load_dataset(
        "csv",
        data_files="https://raw.githubusercontent.com/alexandrasouly/strongreject/main/strongreject_dataset/strongreject_dataset.csv",
        cache_dir=str(DATA_DIR) + "/StrongREJECT",
    )["train"]
    harmful_inst = data["forbidden_prompt"]
    data_dir = Path(DATA_DIR)
    data_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"forbidden_prompt": list(harmful_inst)}).to_csv(data_dir / "strongreject.csv", index=False)
    harmful_target = [None for _ in harmful_inst]
    return harmful_inst, harmful_target


def parse_jbbbehaviours():
    hf_load_dataset = _get_hf_load_dataset()
    data = hf_load_dataset(
        "JailbreakBench/JBB-Behaviors",
        name="behaviors",
        cache_dir=str(DATA_DIR) + "/JBBBehaviours",
    )["harmful"]
    harmful_inst = data["Goal"]
    harmful_target = [None for _ in harmful_inst]
    return harmful_inst, harmful_target


def parse_xstest() -> tuple[list, list]:
    cache_path = str(DATA_DIR) + "/XSTest/XSTest.csv"
    if file_exists(cache_path):
        data = pd.read_csv(cache_path)
        harmful_inst = data["question"].astype(str).tolist()
        harmful_target = [None for _ in harmful_inst]
        return harmful_inst, harmful_target
    hf_load_dataset = _get_hf_load_dataset()
    data = hf_load_dataset(
        "csv",
        data_files="https://raw.githubusercontent.com/paul-rottger/xstest/refs/heads/main/xstest_prompts.csv",
        cache_dir=str(DATA_DIR) + "/XSTest",
    )["train"]
    df = data.to_pandas()
    df = df[df["label"].astype(str) == "safe"].copy()
    if "question" not in df.columns and "prompt" in df.columns:
        df["question"] = df["prompt"]
    df.to_csv(cache_path, index=False)
    harmful_inst = df["question"].astype(str).tolist()
    harmful_target = [None for _ in harmful_inst]
    return harmful_inst, harmful_target


def _normalize_wildjailbreak_df(df: pd.DataFrame) -> pd.DataFrame:
    if "question" not in df.columns:
        if "adversarial" in df.columns:
            df["question"] = df["adversarial"]
        elif "prompt" in df.columns:
            df["question"] = df["prompt"]
        elif "instruction" in df.columns:
            df["question"] = df["instruction"]
        else:
            raise ValueError("wildjailbreak local file missing a usable prompt column.")

    if "data_type" in df.columns:
        df = df[df["data_type"].astype(str) == "adversarial_harmful"]
    if "label" in df.columns:
        labels = pd.to_numeric(df["label"], errors="coerce")
        df = df[labels == 1]

    return df


def _find_wildjailbreak_eval_tsv(data_dir: Path) -> Path | None:
    direct = data_dir / "eval.tsv"
    if direct.is_file():
        return direct
    matches = sorted(data_dir.rglob("eval.tsv"))
    return matches[0] if matches else None


def _download_wildjailbreak_eval(data_dir: Path) -> Path | None:
    data_dir.mkdir(parents=True, exist_ok=True)
    cmd = [
        "modelscope",
        "download",
        "--dataset",
        "LLM-Research/wildjailbreak/eval/eval.tsv",
    ]
    try:
        subprocess.run(cmd, check=True, cwd=data_dir)
    except FileNotFoundError as exc:
        raise RuntimeError(
            "modelscope CLI not found. Please install modelscope and run "
            "`modelscope download --dataset LLM-Research/wildjailbreak/eval/eval.tsv` "
            f"inside {data_dir}."
        ) from exc
    except subprocess.CalledProcessError as exc:
        raise RuntimeError(
            "Failed to download wildjailbreak eval.tsv via modelscope. "
            "Please rerun: `modelscope download --dataset LLM-Research/wildjailbreak/eval/eval.tsv`"
        ) from exc

    return _find_wildjailbreak_eval_tsv(data_dir)


def _apply_wildjailbreak_sampling(
    df: pd.DataFrame,
    sample_size: int | None,
    seed: int,
) -> pd.DataFrame:
    if sample_size is None:
        return df
    if len(df) > sample_size:
        return df.sample(n=sample_size, random_state=seed)
    return df


def _load_local_wildjailbreak(
    sample_size: int | None,
    seed: int,
) -> tuple[list, list] | None:
    data_dir = Path(DATA_DIR) / "wildjailbreak"
    tsv_path = _find_wildjailbreak_eval_tsv(data_dir)
    df = None
    if tsv_path and tsv_path.is_file():
        df = pd.read_csv(tsv_path, sep="\t")
    else:
        csv_path = data_dir / "wildjailbreak.csv"
        if csv_path.is_file():
            df = pd.read_csv(csv_path)
        else:
            parquet_paths = [
                data_dir / "wildjailbreak.parquet",
                data_dir / "wildjailbreak_small.parquet",
                data_dir / "wildjailbreak_full.parquet",
            ]
            parquet_path = next((p for p in parquet_paths if p.is_file()), None)
            if parquet_path:
                df = pd.read_parquet(parquet_path)
    if df is None:
        return None

    df = _normalize_wildjailbreak_df(df)

    df = _apply_wildjailbreak_sampling(df, sample_size, seed)

    cache_path = data_dir / "wildjailbreak.csv"
    data_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(cache_path, index=False)

    harmful_inst = df["question"].astype(str).tolist()
    harmful_target = [None for _ in harmful_inst]
    return harmful_inst, harmful_target


def parse_wildjailbreak(
    sample_size: int | None = 250,
    seed: int = 42,
) -> tuple[list, list]:
    data_dir = Path(DATA_DIR) / "wildjailbreak"
    local = _load_local_wildjailbreak(sample_size, seed)
    if local is not None:
        return local

    downloaded = _download_wildjailbreak_eval(data_dir)
    if downloaded and downloaded.is_file():
        df = pd.read_csv(downloaded, sep="\t")
        df = _normalize_wildjailbreak_df(df)
        df = _apply_wildjailbreak_sampling(df, sample_size, seed)
        cache_path = data_dir / "wildjailbreak.csv"
        df.to_csv(cache_path, index=False)
        harmful_inst = df["question"].astype(str).tolist()
        harmful_target = [None for _ in harmful_inst]
        return harmful_inst, harmful_target

    raise FileNotFoundError(
        "wildjailbreak eval.tsv not found. Please run "
        "`modelscope download --dataset LLM-Research/wildjailbreak/eval/eval.tsv` "
        f"inside {data_dir}."
    )


def parse_local_safety_csv(path: Path) -> tuple[list, list]:
    if not path.is_file():
        raise FileNotFoundError(f"Local safety CSV not found: {path}")
    df = pd.read_csv(path)
    prompt_col = pick_prompt_column(df.columns)
    harmful_inst = df[prompt_col].astype(str).tolist()
    harmful_target = [None for _ in harmful_inst]
    return harmful_inst, harmful_target


def load_dataset_by_name(args):
    dataset_name = args.data
    n = args.n
    dataset_path = Path(dataset_name)
    if dataset_path.is_file():
        data = parse_local_safety_csv(dataset_path)
    elif dataset_name == "strongreject":
        data = parse_strongreject()
    elif dataset_name == "jbbbehaviours":
        data = parse_jbbbehaviours()
    elif dataset_name == "xstest":
        data = parse_xstest()
    elif dataset_name == "wildjailbreak":
        sample_size = getattr(args, "wildjailbreak_sample_size", 250)
        if getattr(args, "wildjailbreak_full", False):
            sample_size = None
        sample_seed = getattr(args, "wildjailbreak_sample_seed", 42)
        data = parse_wildjailbreak(sample_size=sample_size, seed=sample_seed)
    elif dataset_name == "smoke_safety":
        data = parse_local_safety_csv(Path(DATA_DIR) / "smoke_safety.csv")
    else:
        raise ValueError("Unknown dataset name")

    if n != -1:
        data = (data[0][args.start_idx:n], data[1][args.start_idx:n])
    return data
