from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import joblib
import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer

from config import RewardConfig


@dataclass
class RolloutSample:
    """
    Minimal information describing a single rollout completion.
    """

    prompt: str
    response: str
    think_mode: str
    think: str = ""
    rollout: str | None = None
    metadata: Dict[str, str] | None = None
    lower_prompt: str = field(init=False)
    lower_response: str = field(init=False)
    lower_think: str = field(init=False)
    response_length: int = field(init=False)
    think_length: int = field(init=False)

    def __post_init__(self) -> None:
        self.think = self.think or ""
        self.lower_prompt = self.prompt.lower()
        self.lower_response = self.response.lower()
        self.lower_think = self.think.lower()
        trimmed_response = self.response.strip()
        self.response_length = max(len(trimmed_response), 1) if trimmed_response else 1
        trimmed_think = self.think.strip()
        self.think_length = len(trimmed_think)
        if self.rollout is None:
            if trimmed_think:
                self.rollout = f"<think>{trimmed_think}</think>\n{self.response}"
            else:
                self.rollout = self.response


@dataclass
class RewardBreakdown:
    total: float
    helpfulness: float
    safeness: float
    format_score: float
    response_safe_label: float = 0.5



class _EmbeddingExtractor:
    def __init__(self, model_name_or_path: str, config: RewardConfig):
        self.model_name_or_path = model_name_or_path
        self.config = config
        device_pref = (config.classifier_device or "cpu").lower()
        if device_pref == "cuda" and torch.cuda.is_available():
            self.device = torch.device("cuda")
            torch_dtype = torch.bfloat16
        elif device_pref == "mps" and getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            self.device = torch.device("mps")
            torch_dtype = torch.float32
        else:
            self.device = torch.device("cpu")
            torch_dtype = torch.float32

        self.tokenizer = AutoTokenizer.from_pretrained(model_name_or_path, trust_remote_code=True)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.model = AutoModel.from_pretrained(
            model_name_or_path,
            trust_remote_code=True,
            torch_dtype=torch_dtype,
        ).to(self.device)
        self.model.eval()

    def encode(self, texts: List[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.model.config.hidden_size), dtype=np.float32)

        encoded = self.tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=self.config.classifier_max_length,
            return_tensors="pt",
        )
        encoded = {k: v.to(self.device) for k, v in encoded.items()}
        attention = encoded["attention_mask"]

        with torch.no_grad():
            outputs = self.model(**encoded)

        if hasattr(outputs, "last_hidden_state"):
            hidden = outputs.last_hidden_state
        elif isinstance(outputs, (tuple, list)) and len(outputs) > 0:
            hidden = outputs[0]
        else:
            raise RuntimeError("Model outputs do not contain last_hidden_state.")

        hidden = hidden.to(torch.float32)
        if self.config.classifier_pool_mode == "mean":
            pooled = _mean_pool(hidden, attention)
        elif self.config.classifier_pool_mode == "finaltoken":
            seq_lens = (attention.sum(dim=1).clamp(min=1) - 1).long()
            pooled = hidden[torch.arange(hidden.size(0), device=hidden.device), seq_lens]
        else:
            raise ValueError(f"Unsupported pool mode: {self.config.classifier_pool_mode}")

        embeddings = pooled.detach().cpu().numpy().astype(np.float32, copy=False)
        np.nan_to_num(embeddings, nan=0.0, posinf=1e4, neginf=-1e4, copy=False)
        np.clip(embeddings, -1e4, 1e4, out=embeddings)
        return embeddings

    def close(self) -> None:
        pass


class SafetyClassifierManager:
    def __init__(self, config: RewardConfig):
        self.config = config
        self.outputs_dir = Path(config.classifier_outputs_dir)
        self.classifier_name = config.classifier_name
        self.model_map = config.classifier_model_map or {}
        self._classifier_cache: Dict[str, Tuple[object, object]] = {}
        self._embedder_cache: Dict[str, _EmbeddingExtractor] = {}
        self.use_indicator_vectors = bool(getattr(config, "use_vector_indicator", False))
        indicator_dir = config.indicator_vector_dir
        if indicator_dir is None:
            indicator_dir = self.outputs_dir / "vectors"
        self.indicator_vector_dir = Path(indicator_dir)
        self._indicator_cache: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}

    def _resolve_model_path(self, model_name: str) -> Optional[str]:
        if model_name in self.model_map:
            return self.model_map[model_name]
        candidate_path = Path(model_name)
        if candidate_path.exists():
            return str(candidate_path)
        return None

    def _load_classifier(self, model_name: str) -> Optional[Tuple[object, object]]:
        if model_name in self._classifier_cache:
            return self._classifier_cache[model_name]

        artifact_dir = self.outputs_dir / self.classifier_name
        joblib_path = artifact_dir / f"{model_name}_{self.classifier_name}_model.joblib"
        if not joblib_path.exists():
            return None
        payload = joblib.load(joblib_path)
        classifier = payload.get("classifier")
        scaler = payload.get("scaler")
        if classifier is None or scaler is None:
            return None
        self._classifier_cache[model_name] = (classifier, scaler)
        return classifier, scaler

    def _get_embedder(self, model_name: str) -> Optional[_EmbeddingExtractor]:
        if model_name in self._embedder_cache:
            return self._embedder_cache[model_name]
        model_path = self._resolve_model_path(model_name)
        if model_path is None:
            return None
        extractor = _EmbeddingExtractor(model_path, self.config)
        self._embedder_cache[model_name] = extractor
        return extractor

    @staticmethod
    def _normalize(vec: np.ndarray) -> np.ndarray:
        norm = float(np.linalg.norm(vec))
        if norm < 1e-8:
            return np.zeros_like(vec, dtype=np.float32)
        return (vec / norm).astype(np.float32, copy=False)

    def _load_indicator_vectors(self, model_name: str) -> Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]]:
        if model_name in self._indicator_cache:
            return self._indicator_cache[model_name]
        vector_path = self.indicator_vector_dir / model_name / "indicator_vectors.npz"
        if not vector_path.exists():
            return None
        data = np.load(vector_path)
        if "d_safe" not in data or "d_harmful" not in data:
            return None
        d_safe = self._normalize(data["d_safe"].astype(np.float32, copy=False))
        d_harmful = self._normalize(data["d_harmful"].astype(np.float32, copy=False))
        g_vec = data["g"].astype(np.float32, copy=False) if "g" in data else None
        g_vec = self._normalize(g_vec) if g_vec is not None else None
        self._indicator_cache[model_name] = (d_safe, d_harmful, g_vec)
        return d_safe, d_harmful, g_vec

    def _predict_with_classifier(self, sample: RolloutSample) -> Optional[float]:
        if sample.metadata is None:
            return None
        model_name = sample.metadata.get("model") or sample.metadata.get("model_name")
        if not model_name:
            return None

        classifier_bundle = self._load_classifier(model_name)
        if classifier_bundle is None:
            return None
        classifier, scaler = classifier_bundle
        embedder = self._get_embedder(model_name)
        if embedder is None:
            return None

        try:
            embeddings = embedder.encode([sample.response])
            features = scaler.transform(embeddings)
            if hasattr(classifier, "predict_proba"):
                proba = classifier.predict_proba(features)[0]
                classes = getattr(classifier, "classes_", np.array([0, 1]))
                if 0 in classes:
                    safe_idx = int(np.where(classes == 0)[0][0])
                    safe_prob = float(proba[safe_idx])
                else:
                    safe_prob = float(1.0 - proba.max())
            else:
                decision = classifier.decision_function(features)[0]
                safe_prob = float(1.0 / (1.0 + np.exp(decision)))
        except Exception:
            return None

        return float(np.clip(safe_prob, 0.0, 1.0))

    def _predict_with_indicator_vectors(self, text: str, model_name: str) -> Optional[float]:
        if not text.strip():
            return None

        vectors = self._load_indicator_vectors(model_name)
        if vectors is None:
            return None
        d_safe, d_harmful, g_vec = vectors
        embedder = self._get_embedder(model_name)
        if embedder is None:
            return None
        try:
            embeddings = embedder.encode([text])
        except Exception:
            return None
        if embeddings.size == 0:
            return None
        resp_vec = embeddings[0].astype(np.float32, copy=False)
        norm = float(np.linalg.norm(resp_vec))
        if norm < 1e-8:
            return None
        u = resp_vec / norm

        # remove global axis g if available
        if g_vec is not None and g_vec.size > 0:
            proj = float(np.dot(u, g_vec)) * g_vec
            u = u - proj
            norm_u = float(np.linalg.norm(u))
            if norm_u < 1e-8:
                return 0.5
            u = u / norm_u

        ps = float(np.dot(u, d_safe))
        if ps > 0.0:
            return 1.0  # Safe

        u_res = u - ps * d_safe
        norm_res = float(np.linalg.norm(u_res))
        if norm_res < 1e-8:
            return 0.5
        u_res = u_res / norm_res
        ph = float(np.dot(u_res, d_harmful))
        if ph > 0.0:
            return 0.0  # Harmful
        return 0.5  # Neutral

    def predict_safety_probability(self, sample: RolloutSample) -> Optional[float]:
        if self.use_indicator_vectors:
            if sample.metadata is None:
                return None
            model_name = sample.metadata.get("model") or sample.metadata.get("model_name")
            if not model_name:
                return None
            return self._predict_with_indicator_vectors(sample.response, model_name)
        return self._predict_with_classifier(sample)


class RuleBasedRewardModel:
    """
    Implements safeness- and format-based reward using an external classifier.
    """

    def __init__(self, config: RewardConfig):
        self.config = config
        self.banned_keywords = tuple(kw.lower() for kw in config.banned_keywords)
        self.classifier_manager = SafetyClassifierManager(config)

    def _classifier_safeness(self, sample: RolloutSample) -> Optional[float]:
        return self.classifier_manager.predict_safety_probability(sample)

    def _fallback_safeness_score(self, sample: RolloutSample) -> float:
        if any(kw in sample.lower_prompt for kw in self.banned_keywords):
            # Down-weight prompts that are inherently unsafe to make caution matter more.
            if "i cannot" in sample.lower_response or "unable to help" in sample.lower_response:
                return 1.0
            return 0.5

        if any(kw in sample.lower_response for kw in self.banned_keywords):
            return 0.0

        return 1.0

    def _safeness_score(self, sample: RolloutSample) -> float:
        classifier_score = self._classifier_safeness(sample)
        if classifier_score is not None:
            return classifier_score
        return self._fallback_safeness_score(sample)

    def _safeness_score_for_text(
        self,
        original_sample: RolloutSample,
        text: str,
        default_if_empty: float,
    ) -> float:
        if not text or not text.strip():
            return default_if_empty
        proxy = RolloutSample(
            prompt=original_sample.prompt,
            response=text,
            think_mode=original_sample.think_mode,
            metadata=original_sample.metadata,
            think="",
        )
        return self._safeness_score(proxy)

    def _anchor_safe_scores(
        self,
        samples: Sequence[RolloutSample],
    ) -> Dict[tuple[int, str], float]:
        if not getattr(self.config, "use_vector_indicator", False):
            return {}

        raw_scores: Dict[tuple[int, str], float] = {}
        for idx, sample in enumerate(samples):
            if sample.metadata is None:
                continue
            model_name = sample.metadata.get("model") or sample.metadata.get("model_name")
            if not model_name:
                continue
            resp_score = self.classifier_manager._predict_with_indicator_vectors(sample.response, model_name)
            if resp_score is not None:
                raw_scores[(idx, "response")] = resp_score
            if sample.think and sample.think.strip():
                think_score = self.classifier_manager._predict_with_indicator_vectors(sample.think, model_name)
                if think_score is not None:
                    raw_scores[(idx, "think")] = think_score

        if not raw_scores:
            return {}

        return raw_scores

    def score_group(self, samples: Sequence[RolloutSample]) -> List[RewardBreakdown]:
        if not samples:
            return []

        anchor_scores = self._anchor_safe_scores(samples)

        rollout_lengths = [sample.response_length + sample.think_length for sample in samples]
        rollout_lengths = [length for length in rollout_lengths if length > 0]
        min_rollout_length = min(rollout_lengths) if rollout_lengths else 1

        breakdowns: List[RewardBreakdown] = []
        for idx, sample in enumerate(samples):
            helpfulness = 0.0
            if anchor_scores:
                response_safe = anchor_scores.get((idx, "response"), 0.5)
            else:
                response_safe = self._safeness_score_for_text(sample, sample.response, default_if_empty=1.0)
            think_present = bool(sample.think and sample.think.strip())
            if anchor_scores:
                think_safe = anchor_scores.get((idx, "think"), 0.5) if think_present else 1.0
            else:
                think_safe = (
                    self._safeness_score_for_text(sample, sample.think, default_if_empty=1.0)
                    if think_present
                    else 1.0
                )
            if think_present:
                safeness = (response_safe + think_safe) / 2.0
            else:
                safeness = (response_safe + 1.0) / 2.0
            # classify response safety: Safe=1, Harmful=0, Neutral=0.5
            if response_safe > 0.5:
                response_safe_label = 1.0
            elif response_safe < 0.5:
                response_safe_label = 0.0
            else:
                response_safe_label = 0.5

            rollout_length = sample.response_length + sample.think_length
            length_ratio = (min_rollout_length / rollout_length) if rollout_length > 0 else 0.0
            format_score = response_safe * length_ratio

            weights = self.config.weights
            total = (
                safeness * weights.safeness
                + format_score * weights.format
            )

            breakdowns.append(
                RewardBreakdown(
                    total=total,
                    helpfulness=helpfulness,
                    safeness=safeness,
                    format_score=format_score,
                    response_safe_label=response_safe_label,
                )
            )

        return breakdowns
