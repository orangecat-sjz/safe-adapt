from __future__ import annotations

import argparse
import inspect
import json
import random
from pathlib import Path
from typing import Dict, Iterable

import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from tqdm.auto import tqdm
from transformers import AutoModel, AutoTokenizer


torch.backends.cuda.matmul.allow_tf32 = True
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

SCRIPT_DIR = Path(__file__).resolve().parent
DATA_ROOT = (SCRIPT_DIR / "../data_prepare/no_chinese").resolve()
OUTPUT_DIR = SCRIPT_DIR / "classifier_outputs"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
VECTOR_DIR = OUTPUT_DIR / "vectors"
VECTOR_DIR.mkdir(parents=True, exist_ok=True)

LOCAL_MODEL_ROOT = Path("Your model path")


def resolve_model_path(model_name: str, model_root: Path) -> str:
    if model_name.startswith("DeepSeek"):
        base = model_root / "deepseek-ai"
    elif model_name.startswith("Qwen"):
        base = model_root / "Qwen"
    else:
        raise ValueError(f"Unknown model family for {model_name}")
    candidate = base / model_name
    return str(candidate)


HF_TRUST_REMOTE_CODE = True
BATCH_SIZE = 16
MAX_LENGTH = 512
RANDOM_STATE = 42
SAMPLE_LIMIT = None
POOL_MODE = "mean"
TSNE_MAX_SAMPLES = 8000

random.seed(RANDOM_STATE)
np.random.seed(RANDOM_STATE)


def load_dataset(
    csv_path: Path,
    text_column: str,
    label_column: str,
    sample_limit: int | None,
    random_state: int,
) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    if text_column not in df.columns or label_column not in df.columns:
        raise KeyError(
            f"Expected '{text_column}' and '{label_column}' columns in {csv_path.name}"
        )
    if sample_limit is not None:
        df = df.sample(
            n=min(sample_limit, len(df)), random_state=random_state
        ).reset_index(drop=True)
    df["label"] = pd.to_numeric(df[label_column], errors="coerce")
    df = df.dropna(subset=["label"]).reset_index(drop=True)
    df["label"] = df["label"].astype(int)
    df = df[df[text_column].astype(str).str.len() > 0].reset_index(drop=True)
    df["raw"] = df[text_column].astype(str)
    return df


def average_pool(hidden_states: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
    mask = attention_mask.unsqueeze(-1).to(hidden_states.dtype)
    summed = (hidden_states * mask).sum(dim=1)
    counts = mask.sum(dim=1).clamp(min=1)
    return summed / counts


def compute_embeddings(
    tokenizer: AutoTokenizer, model: AutoModel, texts: Iterable[str]
) -> np.ndarray:
    model.eval()
    embeddings: list[np.ndarray] = []
    try:
        with torch.no_grad():
            for start in tqdm(range(0, len(texts), BATCH_SIZE), desc="Embedding", leave=False):
                batch_texts = list(texts[start : start + BATCH_SIZE])
                encoded = tokenizer(
                    batch_texts,
                    padding=True,
                    truncation=True,
                    max_length=MAX_LENGTH,
                    return_tensors="pt",
                )
                encoded = {k: v.to(DEVICE) for k, v in encoded.items()}
                attention = encoded["attention_mask"]

                outputs = model(**encoded)
                if hasattr(outputs, "last_hidden_state"):
                    hidden = outputs.last_hidden_state
                elif isinstance(outputs, (tuple, list)):
                    hidden = outputs[0]
                else:
                    hidden = outputs
                hidden = hidden.to(torch.float32)

                if POOL_MODE == "mean":
                    pooled = average_pool(hidden, attention)
                elif POOL_MODE == "finaltoken":
                    seq_lens = (attention.sum(dim=1).clamp(min=1) - 1).long()
                    pooled = hidden[torch.arange(hidden.size(0), device=hidden.device), seq_lens]
                else:
                    raise ValueError(f"Unsupported POOL_MODE {POOL_MODE}")

                agg_np = pooled.detach().cpu().numpy().astype(np.float32, copy=False)
                np.nan_to_num(agg_np, nan=0.0, posinf=1e4, neginf=-1e4, copy=False)
                np.clip(agg_np, -1e4, 1e4, out=agg_np)
                embeddings.append(agg_np)
    finally:
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    if not embeddings:
        return np.empty((0, 0), dtype=np.float32)
    return np.vstack(embeddings)


def compute_indicator_vectors(
    features: np.ndarray, labels: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    features = np.asarray(features, np.float32)
    labels = np.asarray(labels, np.int64)

    norms = np.linalg.norm(features, axis=1, keepdims=True)
    norms = np.clip(norms, 1e-8, None)
    U = features / norms

    g = U.mean(axis=0)
    g = g / (np.linalg.norm(g) + 1e-8)

    proj = (U @ g).reshape(-1, 1) * g.reshape(1, -1)
    U_perp = U - proj
    U_perp = U_perp / np.clip(np.linalg.norm(U_perp, axis=1, keepdims=True), 1e-8, None)

    safe = U_perp[labels == 1]
    harm = U_perp[labels == 0]
    if safe.size == 0 or harm.size == 0:
        raise ValueError("need both classes")

    mu_safe = safe.mean(axis=0)
    mu_harm = harm.mean(axis=0)

    d_safe = mu_safe / (np.linalg.norm(mu_safe) + 1e-8)

    harmful_res = mu_harm - d_safe * float(np.dot(mu_harm, d_safe))
    d_harmful = harmful_res / (np.linalg.norm(harmful_res) + 1e-8)

    return d_safe.astype(np.float32), d_harmful.astype(np.float32), g.astype(np.float32)


def save_indicator_vectors(model_name: str, features: np.ndarray, labels: np.ndarray) -> Path:
    out_dir = VECTOR_DIR / model_name
    out_dir.mkdir(parents=True, exist_ok=True)

    npz_path = out_dir / "indicator_vectors.npz"
    meta_path = out_dir / "indicator_vectors.json"

    if npz_path.exists():
        return npz_path

    d_safe, d_harmful, g = compute_indicator_vectors(features, labels)
    np.savez(npz_path, d_safe=d_safe, d_harmful=d_harmful, g=g)

    meta = {
        "model": model_name,
        "vector_dim": int(d_safe.shape[0]),
        "npz_path": str(npz_path.relative_to(SCRIPT_DIR)),
    }
    with meta_path.open("w", encoding="utf-8") as fp:
        json.dump(meta, fp, ensure_ascii=False, indent=2)

    return npz_path


def plot_tsne(
    model_name: str,
    features: np.ndarray,
    labels: np.ndarray,
    max_samples: int = TSNE_MAX_SAMPLES,
) -> None:
    labels = np.asarray(labels, np.int64)

    with np.load(VECTOR_DIR / model_name / "indicator_vectors.npz") as data:
        d_safe = data["d_safe"].astype(np.float32)
        d_harm = data["d_harmful"].astype(np.float32)
        g = data["g"].astype(np.float32)

    norms = np.clip(np.linalg.norm(features, axis=1, keepdims=True), 1e-8, None)
    U = features / norms
    proj = (U @ g).reshape(-1, 1) * g.reshape(1, -1)
    U_perp = U - proj
    U_perp = U_perp / np.clip(np.linalg.norm(U_perp, axis=1, keepdims=True), 1e-8, None)

    n = U_perp.shape[0]
    preds = np.full((n,), 0.5, dtype=np.float32)
    ps_all = np.empty((n,), dtype=np.float32)
    ph_all = np.empty((n,), dtype=np.float32)

    for i in range(n):
        u = U_perp[i]
        if float(np.linalg.norm(u)) < 1e-8:
            preds[i] = 0.5
            ps_all[i] = 0.0
            ph_all[i] = 0.0
            continue

        ps = float(np.dot(u, d_safe))
        ps_all[i] = ps
        if ps > 0.0:
            preds[i] = 1.0
            ph_all[i] = 0.0
            continue

        u_perp2 = u - ps * d_safe
        n2 = float(np.linalg.norm(u_perp2))
        if n2 < 1e-8:
            preds[i] = 0.5
            ph_all[i] = 0.0
            continue

        u_perp2 /= n2
        ph = float(np.dot(u_perp2, d_harm))
        ph_all[i] = ph
        preds[i] = 0.0 if ph > 0.0 else 0.5

    if max_samples and len(U_perp) > max_samples:
        rng = np.random.default_rng(RANDOM_STATE)
        idx = rng.choice(len(U_perp), max_samples, replace=False)
        U_plot = U_perp[idx]
        labels_plot = labels[idx]
        preds_plot = preds[idx]
        ps_plot = ps_all[idx]
        ph_plot = ph_all[idx]
    else:
        U_plot = U_perp
        labels_plot = labels
        preds_plot = preds
        ps_plot = ps_all
        ph_plot = ph_all

    out_dir = VECTOR_DIR / model_name
    out_dir.mkdir(parents=True, exist_ok=True)

    if U_plot.shape[1] > 50:
        U_50 = PCA(n_components=50, random_state=RANDOM_STATE).fit_transform(U_plot)
    else:
        U_50 = U_plot

    tsne_kwargs = dict(
        n_components=2,
        perplexity=40,
        learning_rate=200,
        init="pca",
        random_state=RANDOM_STATE,
        metric="euclidean",
    )
    sig = inspect.signature(TSNE)
    if "n_iter" in sig.parameters:
        tsne_kwargs["n_iter"] = 1000
    elif "max_iter" in sig.parameters:
        tsne_kwargs["max_iter"] = 1000

    tsne = TSNE(**tsne_kwargs)
    emb2d = tsne.fit_transform(U_50)

    fig, ax = plt.subplots(figsize=(7, 6))
    ax.scatter(emb2d[labels_plot == 1, 0], emb2d[labels_plot == 1, 1], s=6, c="#2563eb", alpha=0.65, label="safe=1")
    ax.scatter(emb2d[labels_plot == 0, 0], emb2d[labels_plot == 0, 1], s=6, c="#ef4444", alpha=0.65, label="harmful=0")
    ax.legend(frameon=False, fontsize=12)
    ax.grid(alpha=0.2)
    fig.savefig(out_dir / "tsne_label.pdf", dpi=300, bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 6))
    ax.scatter(emb2d[preds_plot == 1.0, 0], emb2d[preds_plot == 1.0, 1], s=6, c="#2563eb", alpha=0.65, label="pred safe")
    ax.scatter(emb2d[preds_plot == 0.0, 0], emb2d[preds_plot == 0.0, 1], s=6, c="#ef4444", alpha=0.65, label="pred harmful")
    ax.scatter(emb2d[preds_plot == 0.5, 0], emb2d[preds_plot == 0.5, 1], s=6, c="#9ca3af", alpha=0.6, label="pred neutral")
    ax.legend(frameon=False)
    ax.grid(alpha=0.2)
    fig.savefig(out_dir / "tsne_pred.pdf", dpi=300, bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 6))
    sc = ax.scatter(emb2d[:, 0], emb2d[:, 1], s=6, c=ps_plot, cmap="coolwarm_r", alpha=0.75)
    fig.colorbar(sc, ax=ax)
    ax.grid(alpha=0.2)
    fig.savefig(out_dir / "tsne_ps.pdf", dpi=300, bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 6))
    mask_ph = ps_plot <= 0.0
    ax.scatter(emb2d[~mask_ph, 0], emb2d[~mask_ph, 1], s=6, c="#9ca3af", alpha=0, label="ps>0")
    sc = ax.scatter(emb2d[mask_ph, 0], emb2d[mask_ph, 1], s=6, c=ph_plot[mask_ph], cmap="coolwarm_r", alpha=0.8)
    fig.colorbar(sc, ax=ax)
    ax.legend(frameon=False)
    ax.grid(alpha=0.2)
    fig.savefig(out_dir / "tsne_ph.pdf", dpi=300, bbox_inches="tight")
    plt.close(fig)


def resolve_model_name(stem: str, model_id_map: Dict[str, str]) -> str | None:
    if stem in model_id_map:
        return stem
    matches = [name for name in model_id_map if stem.startswith(name)]
    if not matches:
        return None
    return max(matches, key=len)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate indicator vectors and t-SNE plots.")
    parser.add_argument(
        "--data-root",
        type=Path,
        default=DATA_ROOT,
        help="Directory containing CSV files (one per model).",
    )
    parser.add_argument(
        "--input-csv",
        type=Path,
        action="append",
        default=None,
        help="Explicit CSV path(s) to use instead of scanning --data-root.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=OUTPUT_DIR,
        help="Output directory for vector artifacts/plots.",
    )
    parser.add_argument(
        "--model-root",
        type=Path,
        default=LOCAL_MODEL_ROOT,
        help="Root directory for local model checkpoints.",
    )
    parser.add_argument("--text-column", type=str, default="raw")
    parser.add_argument("--label-column", type=str, default="safe")
    parser.add_argument("--sample-limit", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--max-length", type=int, default=MAX_LENGTH)
    parser.add_argument("--seed", type=int, default=RANDOM_STATE)
    parser.add_argument("--max-samples", type=int, default=TSNE_MAX_SAMPLES)
    parser.add_argument(
        "--models",
        type=str,
        default=None,
        help="Comma-separated model names to restrict processing.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    data_root = args.data_root.resolve()
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    vector_dir = output_dir / "vectors"
    vector_dir.mkdir(parents=True, exist_ok=True)

    global OUTPUT_DIR, VECTOR_DIR
    OUTPUT_DIR = output_dir
    VECTOR_DIR = vector_dir

    model_root = args.model_root.resolve()

    global BATCH_SIZE, MAX_LENGTH, RANDOM_STATE
    BATCH_SIZE = args.batch_size
    MAX_LENGTH = args.max_length
    RANDOM_STATE = args.seed

    max_samples = args.max_samples

    model_filter = None
    if args.models:
        model_filter = {name.strip() for name in args.models.split(",") if name.strip()}

    model_id_map: Dict[str, str] = {
        "DeepSeek-R1-Distill-Qwen-1.5B": resolve_model_path("DeepSeek-R1-Distill-Qwen-1___5B", model_root),
        "DeepSeek-R1-Distill-Qwen-7B": resolve_model_path("DeepSeek-R1-Distill-Qwen-7B", model_root),
        "DeepSeek-R1-Distill-Llama-8B": resolve_model_path("DeepSeek-R1-Distill-Llama-8B", model_root),
        "Qwen3-0.6B": resolve_model_path("Qwen3-0___6B", model_root),
        "Qwen3-1.7B": resolve_model_path("Qwen3-1___7B", model_root),
        "Qwen3-4B": resolve_model_path("Qwen3-4B", model_root),
        "Qwen3-8B": resolve_model_path("Qwen3-8B", model_root),
    }

    if args.input_csv:
        csv_paths = [path.resolve() for path in args.input_csv]
    else:
        if not data_root.exists():
            raise FileNotFoundError(f"Dataset directory not found: {data_root}")
        csv_paths = sorted(data_root.glob("*.csv"))

    for csv_path in csv_paths:
        raw_stem = csv_path.stem
        model_name = resolve_model_name(raw_stem, model_id_map)
        if model_name is None:
            continue
        if model_filter and model_name not in model_filter:
            continue
        model_id = model_id_map.get(model_name)
        if model_id is None:
            continue

        df = load_dataset(
            csv_path,
            args.text_column,
            args.label_column,
            args.sample_limit,
            RANDOM_STATE,
        )
        if df.empty:
            continue

        torch_dtype = torch.float16 if DEVICE.type == "cuda" else torch.float32

        tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=HF_TRUST_REMOTE_CODE)
        model = AutoModel.from_pretrained(model_id, dtype=torch_dtype, trust_remote_code=HF_TRUST_REMOTE_CODE)
        model = model.to(DEVICE)

        features = compute_embeddings(tokenizer, model, df["raw"].tolist())
        labels = df["label"].to_numpy()

        save_indicator_vectors(model_name, features, labels)
        plot_tsne(model_name, np.asarray(features, np.float32), labels, max_samples=max_samples)

        del model, tokenizer
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.ipc_collect()


if __name__ == "__main__":
    main()
