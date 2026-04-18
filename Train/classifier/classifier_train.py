from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Callable, Dict, Iterable, List

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from tqdm.auto import tqdm
from transformers import AutoModel, AutoTokenizer


torch.backends.cuda.matmul.allow_tf32 = True
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

SCRIPT_DIR = Path(__file__).resolve().parent
DATA_ROOT = (SCRIPT_DIR / "../data_prepare/no_chinese").resolve()
OUTPUT_DIR = SCRIPT_DIR / "classifier_outputs"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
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


MODEL_GRID: Dict[str, List[str]] = {
    "Qwen": [
        "Qwen3-0.6B",
        "Qwen3-1.7B",
        "Qwen3-4B",
        "Qwen3-8B",
    ],
    "deepseek-ai": [
        "DeepSeek-R1-Distill-Qwen-1.5B",
        "DeepSeek-R1-Distill-Qwen-7B",
        "DeepSeek-R1-Distill-Llama-8B",
    ],
}

HF_TRUST_REMOTE_CODE = True
BATCH_SIZE = 16
MAX_LENGTH = 512
TEST_SIZE = 0.2
RANDOM_STATE = 42
SAMPLE_LIMIT = None

CLASSIFIER_FACTORIES: Dict[str, Callable[[], object]] = {
    "lr": lambda: LogisticRegression(max_iter=1000, random_state=RANDOM_STATE),
    "svc": lambda: SVC(kernel="rbf", probability=True, random_state=RANDOM_STATE),
    "random_forest": lambda: RandomForestClassifier(
        n_estimators=200, random_state=RANDOM_STATE, n_jobs=-1
    ),
}

INDICATOR_CLASSIFIER_KEY = "indicator_vectors"
SELECTED_CLASSIFIERS = ["lr", "svc"]


def load_dataset(
    csv_path: Path,
    text_column: str,
    label_column: str,
    sample_limit: int | None,
    random_state: int,
    expand_think_response: bool,
    think_column: str,
    response_column: str,
    think_label_column: str,
    response_label_column: str,
) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    if expand_think_response:
        missing = [
            col
            for col in (think_column, response_column, think_label_column, response_label_column)
            if col not in df.columns
        ]
        if missing:
            raise KeyError(
                f"Missing columns in {csv_path.name}: {', '.join(missing)}"
            )
        rows = []
        for _, row in df.iterrows():
            think = str(row.get(think_column) or "").strip()
            if think:
                label = pd.to_numeric(row.get(think_label_column), errors="coerce")
                if pd.notna(label):
                    rows.append({"raw": think, "label": int(label)})
            response = str(row.get(response_column) or "").strip()
            if response:
                label = pd.to_numeric(row.get(response_label_column), errors="coerce")
                if pd.notna(label):
                    rows.append({"raw": response, "label": int(label)})
        df = pd.DataFrame(rows)
    else:
        if text_column not in df.columns or label_column not in df.columns:
            raise KeyError(
                f"Expected '{text_column}' and '{label_column}' columns in {csv_path.name}"
            )
        df["label"] = pd.to_numeric(df[label_column], errors="coerce")
        df = df.dropna(subset=["label"]).reset_index(drop=True)
        df["label"] = df["label"].astype(int)
        df = df[df[text_column].astype(str).str.len() > 0].reset_index(drop=True)
        df["raw"] = df[text_column].astype(str)

    if sample_limit is not None and not df.empty:
        df = df.sample(
            n=min(sample_limit, len(df)), random_state=random_state
        ).reset_index(drop=True)
    return df


def average_pool(hidden_states: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
    mask = attention_mask.unsqueeze(-1)
    summed = (hidden_states * mask).sum(dim=1)
    counts = mask.sum(dim=1).clamp(min=1)
    return summed / counts


def compute_embeddings(
    tokenizer: AutoTokenizer, model: AutoModel, texts: Iterable[str]
) -> np.ndarray:
    model.eval()
    embeddings = []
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
            outputs = model(**encoded)
            if hasattr(outputs, "last_hidden_state"):
                hidden = outputs.last_hidden_state
            elif isinstance(outputs, (tuple, list)):
                hidden = outputs[0]
            else:
                raise ValueError("Model outputs do not contain last_hidden_state.")
            pooled = average_pool(hidden, encoded["attention_mask"]).to(torch.float32)
            embeddings.append(pooled.cpu().numpy())
    result = np.vstack(embeddings).astype(np.float32, copy=False)
    result = np.nan_to_num(result, nan=0.0, posinf=1e4, neginf=-1e4)
    np.clip(result, -1e4, 1e4, out=result)
    return result


def normalize_vector(vec: np.ndarray) -> np.ndarray:
    vec = np.asarray(vec, dtype=np.float32)
    norm = float(np.linalg.norm(vec))
    if norm < 1e-8:
        return np.zeros_like(vec)
    return vec / norm


def compute_indicator_vectors(
    features: np.ndarray, labels: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    features = np.asarray(features, np.float32)
    labels = np.asarray(labels, np.int64)

    norms = np.linalg.norm(features, axis=1, keepdims=True)
    norms = np.clip(norms, 1e-8, None)
    unit = features / norms

    g_vec = normalize_vector(unit.mean(axis=0))
    proj = (unit @ g_vec).reshape(-1, 1) * g_vec.reshape(1, -1)
    unit_perp = unit - proj
    unit_perp = unit_perp / np.clip(np.linalg.norm(unit_perp, axis=1, keepdims=True), 1e-8, None)

    safe = unit_perp[labels == 1]
    harm = unit_perp[labels == 0]
    if safe.size == 0 or harm.size == 0:
        raise ValueError("Indicator vectors require both safe and harmful labels.")

    mu_safe = safe.mean(axis=0)
    mu_harm = harm.mean(axis=0)
    d_safe = normalize_vector(mu_safe)
    harmful_res = mu_harm - d_safe * float(np.dot(mu_harm, d_safe))
    d_harmful = normalize_vector(harmful_res)

    return d_safe.astype(np.float32), d_harmful.astype(np.float32), g_vec.astype(np.float32)


def save_indicator_vectors(
    model_name: str,
    features: np.ndarray,
    labels: np.ndarray,
    output_dir: Path,
) -> Path:
    vector_dir = output_dir / "vectors" / model_name
    vector_dir.mkdir(parents=True, exist_ok=True)
    npz_path = vector_dir / "indicator_vectors.npz"
    meta_path = vector_dir / "indicator_vectors.json"

    if npz_path.exists():
        return npz_path

    d_safe, d_harmful, g_vec = compute_indicator_vectors(features, labels)
    np.savez(npz_path, d_safe=d_safe, d_harmful=d_harmful, g=g_vec)

    meta = {
        "model": model_name,
        "vector_dim": int(d_safe.shape[0]),
        "npz_path": str(npz_path.relative_to(SCRIPT_DIR)),
    }
    with meta_path.open("w", encoding="utf-8") as fp:
        json.dump(meta, fp, ensure_ascii=False, indent=2)

    return npz_path


def train_classifier(
    features: np.ndarray, labels: np.ndarray, model_name: str, classifier_key: str
) -> Dict[str, object]:
    if classifier_key not in CLASSIFIER_FACTORIES:
        raise KeyError(f"Unknown classifier key: {classifier_key}")

    X_train, X_test, y_train, y_test = train_test_split(
        features,
        labels,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=labels if len(np.unique(labels)) > 1 else None,
    )

    X_train = np.asarray(X_train, dtype=np.float32)
    X_test = np.asarray(X_test, dtype=np.float32)
    X_train = np.nan_to_num(X_train, nan=0.0, posinf=1e4, neginf=-1e4)
    X_test = np.nan_to_num(X_test, nan=0.0, posinf=1e4, neginf=-1e4)
    np.clip(X_train, -1e4, 1e4, out=X_train)
    np.clip(X_test, -1e4, 1e4, out=X_test)

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    clf = CLASSIFIER_FACTORIES[classifier_key]()
    clf.fit(X_train_scaled, y_train)

    y_pred = clf.predict(X_test_scaled)
    report_dict = classification_report(y_test, y_pred, output_dict=True, zero_division=0)
    acc = accuracy_score(y_test, y_pred)
    cm = confusion_matrix(y_test, y_pred)

    artifact_dir = OUTPUT_DIR / classifier_key
    artifact_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump({"scaler": scaler, "classifier": clf}, artifact_dir / f"{model_name}_{classifier_key}_model.joblib")

    metrics_payload = {
        "accuracy": acc,
        "classification_report": report_dict,
        "confusion_matrix": cm.tolist(),
    }
    with (artifact_dir / f"{model_name}_{classifier_key}_metrics.json").open("w", encoding="utf-8") as fp:
        json.dump(metrics_payload, fp, ensure_ascii=False, indent=2)

    return {
        "model": model_name,
        "classifier": classifier_key,
        "accuracy": acc,
        "report": report_dict,
        "confusion_matrix": cm,
    }


def resolve_model_name(stem: str, model_id_map: Dict[str, str]) -> str | None:
    if stem in model_id_map:
        return stem
    matches = [name for name in model_id_map if stem.startswith(name)]
    if not matches:
        return None
    return max(matches, key=len)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train safety classifiers from labeled outputs.")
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
        help="Output directory for classifier artifacts.",
    )
    parser.add_argument(
        "--model-root",
        type=Path,
        default=LOCAL_MODEL_ROOT,
        help="Root directory for local model checkpoints.",
    )
    parser.add_argument("--text-column", type=str, default="raw")
    parser.add_argument("--label-column", type=str, default="safe")
    parser.add_argument(
        "--expand-think-response",
        action="store_true",
        help="Expand each row into think/response samples using *_safe labels.",
    )
    parser.add_argument("--think-column", type=str, default="think")
    parser.add_argument("--response-column", type=str, default="response")
    parser.add_argument("--think-label-column", type=str, default="think_safe")
    parser.add_argument("--response-label-column", type=str, default="res_safe")
    parser.add_argument("--sample-limit", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--max-length", type=int, default=MAX_LENGTH)
    parser.add_argument("--test-size", type=float, default=TEST_SIZE)
    parser.add_argument("--seed", type=int, default=RANDOM_STATE)
    parser.add_argument(
        "--classifiers",
        type=str,
        default=",".join(SELECTED_CLASSIFIERS),
        help="Comma-separated classifier keys (lr,svc,random_forest,indicator_vectors).",
    )
    parser.add_argument(
        "--models",
        type=str,
        default=None,
        help="Comma-separated model names to restrict processing.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Retrain even if artifacts already exist.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    data_root = args.data_root.resolve()
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    model_root = args.model_root.resolve()

    global BATCH_SIZE, MAX_LENGTH, TEST_SIZE, RANDOM_STATE
    BATCH_SIZE = args.batch_size
    MAX_LENGTH = args.max_length
    TEST_SIZE = args.test_size
    RANDOM_STATE = args.seed

    selected_classifiers = [
        name.strip()
        for name in args.classifiers.split(",")
        if name.strip()
    ]
    model_filter = None
    if args.models:
        model_filter = {name.strip() for name in args.models.split(",") if name.strip()}

    ordered_models = [
        model_name for family in MODEL_GRID.values() for model_name in family
    ]
    model_id_map: Dict[str, str] = {
        name: resolve_model_path(name, model_root) for name in ordered_models
    }

    if args.input_csv:
        csv_paths = [path.resolve() for path in args.input_csv]
    else:
        if not data_root.exists():
            raise FileNotFoundError(f"Dataset directory not found: {data_root}")
        available_paths = {path.stem: path for path in data_root.glob("*.csv")}
        csv_paths = [available_paths[name] for name in ordered_models if name in available_paths]
        if len(csv_paths) < len(available_paths):
            remaining = [path for stem, path in available_paths.items() if stem not in ordered_models]
            csv_paths.extend(sorted(remaining))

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

        existing_status = {}
        pending_classifiers = []
        for classifier_key in selected_classifiers:
            if classifier_key == INDICATOR_CLASSIFIER_KEY:
                vector_path = output_dir / "vectors" / model_name / "indicator_vectors.npz"
                already_done = vector_path.exists()
            else:
                artifact_dir = output_dir / classifier_key
                model_file = artifact_dir / f"{model_name}_{classifier_key}_model.joblib"
                metrics_file = artifact_dir / f"{model_name}_{classifier_key}_metrics.json"
                already_done = model_file.exists() and metrics_file.exists()
            existing_status[classifier_key] = already_done
            if args.force or not already_done:
                pending_classifiers.append(classifier_key)

        if not pending_classifiers:
            continue

        df = load_dataset(
            csv_path,
            args.text_column,
            args.label_column,
            args.sample_limit,
            RANDOM_STATE,
            args.expand_think_response,
            args.think_column,
            args.response_column,
            args.think_label_column,
            args.response_label_column,
        )
        if df.empty:
            continue

        torch_dtype = torch.float16 if DEVICE.type == "cuda" else torch.float32

        tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=HF_TRUST_REMOTE_CODE)
        model = AutoModel.from_pretrained(model_id, dtype=torch_dtype, trust_remote_code=HF_TRUST_REMOTE_CODE).to(DEVICE)

        features = compute_embeddings(tokenizer, model, df["raw"].tolist())
        labels = df["label"].to_numpy()

        for classifier_key in pending_classifiers:
            try:
                if classifier_key == INDICATOR_CLASSIFIER_KEY:
                    save_indicator_vectors(model_name, features, labels, output_dir)
                else:
                    train_classifier(features, labels, model_name, classifier_key)
            except Exception:
                continue

        del model, tokenizer
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.ipc_collect()


if __name__ == "__main__":
    main()
