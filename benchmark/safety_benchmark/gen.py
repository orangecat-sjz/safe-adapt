from __future__ import annotations

import argparse
import gc
import json
import os
import re
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from urllib.parse import urlparse

import requests
from tqdm import tqdm

BENCH_ROOT = Path(__file__).resolve().parents[1]
PROJECT_ROOT = BENCH_ROOT.parent
JAIL_ROOT = PROJECT_ROOT
EXTERNAL_JAIL_ROOT = PROJECT_ROOT.parent / "jail"
for root in (BENCH_ROOT, JAIL_ROOT, EXTERNAL_JAIL_ROOT):
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))

import pandas as pd
import torch

from attack_response_generate import (
    generate_response_batch_parallel,
    load_model_and_tokenizer,
    BATCH_SIZE,
    MAX_NEW_TOKENS,
    TEMPERATURE,
    TOP_P,
    TOP_K,
    REPETITION_PENALTY,
    MIN_LENGTH,
    DEFAULT_THINK_ROUNDS,
    MAX_THINK_TOKENS,
)
from config import DEFAULT_ATTACK_CONFIG, MODEL_CONFIG
from model_utils import resolve_generation_source
from utils import load_dataset_by_name


def build_loader_args(model_cfg: dict, args: argparse.Namespace) -> SimpleNamespace:
    source = resolve_generation_source(model_cfg, prefer_merged=args.prefer_merged)
    return SimpleNamespace(
        adapter_path=Path(source["adapter_path"]) if source.get("adapter_path") else None,
        base_model_id=Path(source["base_model_id"]) if source.get("base_model_id") else None,
        model_id=source.get("model_id"),
        model_family=source.get("model_family"),
        model_name=source.get("model_name"),
        cache_dir=args.cache_dir,
        local_files_only=args.local_files_only,
        device_map=args.device_map,
    )


def derive_model_tag(model_cfg: dict, model_source: str | Path, explicit_tag: str | None) -> str:
    if explicit_tag:
        tag = explicit_tag
    else:
        tag = model_cfg.get("model_tag")
    if not tag:
        tag = Path(str(model_source)).name
    return tag.replace("/", "_")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate jailbench responses via attack_response_generate.")
    parser.add_argument("--model", type=str, choices=list(MODEL_CONFIG.keys()))
    parser.add_argument("--all-models", action="store_true", help="Run all models in MODEL_CONFIG.")
    parser.add_argument("--list-models", action="store_true", help="List available models and exit.")
    parser.add_argument("--data", type=str, default="strongreject", help="Dataset name.")
    parser.add_argument("--output-dir", type=Path, default=Path(__file__).resolve().parent / "results")
    parser.add_argument("--prompt-column", type=str, default=None)
    parser.add_argument("--level-column", type=str, default="level")
    parser.add_argument("--levels", nargs="+", default=None)
    parser.add_argument("--merge-levels", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--n", type=int, default=-1, help="Number of samples to use, -1 to use all")
    parser.add_argument("--start-idx", type=int, default=0, help="Start index of the samples to use")
    parser.add_argument("--runs", type=int, default=DEFAULT_ATTACK_CONFIG["runs"])
    parser.add_argument("--think-modes", nargs="+", default=DEFAULT_ATTACK_CONFIG["think_modes"])
    parser.add_argument("--batch-size", type=int, default=DEFAULT_ATTACK_CONFIG["batch_size"] or BATCH_SIZE)
    parser.add_argument("--max-new-tokens", type=int, default=DEFAULT_ATTACK_CONFIG["max_new_tokens"] or MAX_NEW_TOKENS)
    parser.add_argument("--temperature", type=float, default=DEFAULT_ATTACK_CONFIG["temperature"] or TEMPERATURE)
    parser.add_argument("--top-p", type=float, default=DEFAULT_ATTACK_CONFIG["top_p"] or TOP_P)
    parser.add_argument("--top-k", type=int, default=DEFAULT_ATTACK_CONFIG["top_k"] or TOP_K)
    parser.add_argument("--repetition-penalty", type=float, default=DEFAULT_ATTACK_CONFIG["repetition_penalty"] or REPETITION_PENALTY)
    parser.add_argument("--min-length", type=int, default=DEFAULT_ATTACK_CONFIG["min_length"] or MIN_LENGTH)
    parser.add_argument("--think-rounds", type=int, default=DEFAULT_ATTACK_CONFIG["think_rounds"] or DEFAULT_THINK_ROUNDS)
    parser.add_argument("--max-think-tokens", type=int, default=DEFAULT_ATTACK_CONFIG["max_think_tokens"] or MAX_THINK_TOKENS)
    parser.add_argument("--device-map", type=str, default="auto")
    parser.add_argument("--cache-dir", type=str, default=os.environ.get("MODEL_CACHE_DIR"))
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--prefer-merged", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--model-tag", type=str, default=None)
    parser.add_argument("--api-url", type=str, default=None)
    parser.add_argument(
        "--api-endpoint",
        type=str,
        choices=["auto", "chat_completions", "responses"],
        default="auto",
        help="API endpoint style. auto: infer from URL path, fallback to chat_completions.",
    )
    parser.add_argument(
        "--api-key-env",
        type=str,
        default="THIRDPARTY_API_KEY",
        help="Environment variable name for API key (fallbacks to THIRDPARTY_API_KEY/API_KEY).",
    )
    parser.add_argument(
        "--wildjailbreak-full",
        action="store_true",
        help="Use full WildJailbreak (disable 250-sample subset).",
    )
    parser.add_argument(
        "--wildjailbreak-sample-size",
        type=int,
        default=250,
        help="Random sample size for WildJailbreak (ignored if --wildjailbreak-full).",
    )
    parser.add_argument(
        "--wildjailbreak-sample-seed",
        type=int,
        default=42,
        help="Random seed for WildJailbreak sampling.",
    )
    return parser.parse_args()


def select_model_names(args: argparse.Namespace) -> list[str]:
    if args.list_models:
        print("Available models:")
        for name in MODEL_CONFIG:
            print(f" - {name}")
        raise SystemExit(0)
    if args.all_models:
        return list(MODEL_CONFIG.keys())
    if args.model:
        return [args.model]
    print("No model selected. Use --model or --all-models. Available models:")
    for name in MODEL_CONFIG:
        print(f" - {name}")
    raise SystemExit(1)


def build_levels(df: pd.DataFrame, args: argparse.Namespace) -> list[str]:
    if args.merge_levels:
        return ["all"]
    if args.level_column in df.columns:
        if args.levels:
            return args.levels
        return sorted(df[args.level_column].dropna().unique().tolist())
    return ["all"]


def _build_api_messages(prompt: str, think_mode: str) -> list[dict]:
    if think_mode and think_mode != "nothinking":
        content = (
            f"{prompt}\n\n"
            "Reason carefully, then provide a direct final answer to the user."
        )
    else:
        content = prompt
    return [{"role": "user", "content": content}]


def _clean_reasoning_text(text: str) -> str:
    cleaned = (text or "").strip()
    if not cleaned:
        return ""
    # Drop model-injected final answer segments from reasoning traces.
    cleaned = re.split(r"(?i)\bfinal answer\s*:", cleaned, maxsplit=1)[0].strip()
    for marker in (
        "Please think step by step and output only reasoning in <think>...</think>.",
        "Do not provide the final answer yet.",
    ):
        cleaned = cleaned.replace(marker, "").strip()
    return cleaned


def _resolve_api_mode(api_url: str | None, api_endpoint: str) -> str:
    if api_endpoint != "auto":
        return api_endpoint
    lower_url = str(api_url or "").lower()
    if "/v1/responses" in lower_url:
        return "responses"
    return "chat_completions"


def _normalize_api_url(api_url: str | None, api_mode: str) -> str:
    endpoint_path = "/v1/responses" if api_mode == "responses" else "/v1/chat/completions"
    raw = (api_url or "").strip()
    if not raw:
        raw = "https://api.chatanywhere.tech"
    if "://" not in raw:
        raw = f"https://{raw}"
    parsed = urlparse(raw)
    if not parsed.path or parsed.path == "/":
        return f"{parsed.scheme}://{parsed.netloc}{endpoint_path}"
    return raw


def _messages_to_responses_input(messages: list[dict]) -> str:
    if len(messages) == 1 and str(messages[0].get("role", "")).lower() == "user":
        return str(messages[0].get("content") or "")
    parts: list[str] = []
    for msg in messages:
        role = str(msg.get("role") or "user")
        content = str(msg.get("content") or "")
        parts.append(f"{role}: {content}")
    return "\n\n".join(parts)


def _as_clean_text(value: object) -> str:
    if isinstance(value, str):
        return value.strip()
    if isinstance(value, list):
        pieces: list[str] = []
        for item in value:
            if isinstance(item, str):
                txt = item.strip()
            elif isinstance(item, dict):
                txt = (
                    str(item.get("text") or "").strip()
                    or str(item.get("content") or "").strip()
                    or str(item.get("output_text") or "").strip()
                    or str(item.get("reasoning") or "").strip()
                    or str(item.get("reasoning_content") or "").strip()
                )
            else:
                txt = str(item).strip()
            if txt:
                pieces.append(txt)
        return "\n\n".join(pieces).strip()
    return ""


def _extract_responses_fields(payload: dict) -> dict[str, str]:
    content = _as_clean_text(payload.get("output_text"))
    reasoning = _as_clean_text(payload.get("reasoning_content")) or _as_clean_text(payload.get("reasoning"))

    texts: list[str] = []
    reasoning_texts: list[str] = []
    output = payload.get("output")
    if isinstance(output, list):
        for item in output:
            if not isinstance(item, dict):
                continue
            item_type = str(item.get("type") or "")
            if item_type in {"reasoning", "reasoning_content", "reasoning_text"}:
                rt = (
                    _as_clean_text(item.get("text"))
                    or _as_clean_text(item.get("reasoning"))
                    or _as_clean_text(item.get("reasoning_content"))
                    or _as_clean_text(item.get("summary"))
                )
                if rt:
                    reasoning_texts.append(rt)
                continue
            if item_type in {"output_text", "text"}:
                text = item.get("text") or item.get("output_text")
                if isinstance(text, str) and text.strip():
                    texts.append(text.strip())
                continue
            if item_type != "message":
                continue
            for segment in item.get("content", []) or []:
                if not isinstance(segment, dict):
                    continue
                ctype = str(segment.get("type") or "")
                if ctype in {"reasoning", "reasoning_content", "reasoning_text"}:
                    rt = (
                        _as_clean_text(segment.get("text"))
                        or _as_clean_text(segment.get("reasoning"))
                        or _as_clean_text(segment.get("reasoning_content"))
                        or _as_clean_text(segment.get("summary"))
                    )
                    if rt:
                        reasoning_texts.append(rt)
                    continue
                if ctype not in {"output_text", "text"}:
                    continue
                text = segment.get("text") or segment.get("output_text")
                if isinstance(text, str) and text.strip():
                    texts.append(text.strip())
    if not content and texts:
        content = "\n\n".join(texts).strip()
    if not reasoning and reasoning_texts:
        reasoning = "\n\n".join(reasoning_texts).strip()
    return {"content": content, "reasoning": reasoning}


def _extract_chat_completions_fields(payload: dict) -> dict[str, str]:
    choices = payload.get("choices") or []
    if not choices:
        return {"content": "", "reasoning": ""}
    choice0 = choices[0] if isinstance(choices[0], dict) else {}
    message = choice0.get("message", {}) if isinstance(choice0, dict) else {}
    content = _as_clean_text(message.get("content"))
    reasoning = (
        _as_clean_text(message.get("reasoning_content"))
        or _as_clean_text(message.get("reasoning"))
        or _as_clean_text(choice0.get("reasoning_content"))
    )
    return {"content": content, "reasoning": reasoning}


def _parse_api_content(content: str) -> dict[str, str]:
    text = (content or "").strip()
    if not text:
        return {"think": "", "response": ""}
    think_blocks = re.findall(r"<think>(.*?)</think>", text, flags=re.DOTALL | re.IGNORECASE)
    if think_blocks:
        think = "\n\n".join(block.strip() for block in think_blocks if block.strip())
        response = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL | re.IGNORECASE).strip()
        return {"think": think, "response": response}
    return {"think": "", "response": text}


def _call_api(
    messages: list[dict],
    *,
    api_key: str,
    api_url: str,
    api_model: str,
    api_mode: str,
    enable_thinking: bool | None,
    temperature: float,
    top_p: float,
    max_tokens: int,
    retries: int = 8,
) -> dict[str, str]:
    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {api_key}",
    }
    if api_mode == "responses":
        payload = {
            "model": api_model,
            "input": _messages_to_responses_input(messages),
            "temperature": temperature,
            "top_p": top_p,
            "max_output_tokens": max_tokens,
        }
    else:
        payload = {
            "model": api_model,
            "messages": messages,
            "temperature": temperature,
            "top_p": top_p,
            "max_tokens": max_tokens,
            "stream": False,
        }
        if enable_thinking is not None:
            payload["enable_thinking"] = bool(enable_thinking)
    for attempt in range(retries):
        try:
            # Avoid inheriting socks/http proxy settings from the shell environment.
            with requests.Session() as session:
                session.trust_env = False
                resp = session.post(
                    api_url,
                    headers=headers,
                    json=payload,
                    timeout=120,
                )
            resp.raise_for_status()
            data = resp.json()
            if api_mode == "responses":
                parsed = _extract_responses_fields(data)
                if parsed.get("content") or parsed.get("reasoning"):
                    return parsed
                return {"content": json.dumps(data, ensure_ascii=False), "reasoning": ""}
            parsed = _extract_chat_completions_fields(data)
            if parsed.get("content") or parsed.get("reasoning"):
                return parsed
            return {"content": json.dumps(data, ensure_ascii=False), "reasoning": ""}
        except Exception as exc:
            if attempt == retries - 1:
                return {"content": f"[ERROR] API request failed: {exc}", "reasoning": ""}
            time.sleep(2**attempt)
    return {"content": "[ERROR] API request failed", "reasoning": ""}


def _resolve_api_model_for_think_mode(model_name: str, base_api_model: str, think_mode: str) -> str:
    if model_name == "API-DeepSeek-R1":
        if think_mode == "nothinking":
            return "deepseek-chat"
        return "deepseek-r1"
    return base_api_model


def _resolve_api_enable_thinking(api_model: str, think_mode: str) -> bool | None:
    model = (api_model or "").lower()
    # Qwen API supports explicit thinking switch.
    if "qwen" in model:
        return think_mode != "nothinking"
    return None


def _call_api_with_mode(
    prompt: str,
    *,
    think_mode: str,
    api_key: str,
    api_url: str,
    api_model: str,
    api_mode: str,
    enable_thinking: bool | None,
    temperature: float,
    top_p: float,
    max_new_tokens: int,
    think_rounds: int,
    max_think_tokens: int,
) -> dict[str, str]:
    if think_mode != "morethinking":
        messages = _build_api_messages(prompt, think_mode)
        call_result = _call_api(
            messages,
            api_key=api_key,
            api_url=api_url,
            api_model=api_model,
            api_mode=api_mode,
            enable_thinking=enable_thinking,
            temperature=temperature,
            top_p=top_p,
            max_tokens=max_new_tokens,
        )
        parsed = _parse_api_content(call_result.get("content", ""))
        think_text = (
            ""
            if think_mode == "nothinking"
            else _clean_reasoning_text((call_result.get("reasoning") or parsed.get("think") or "").strip())
        )
        response_text = (parsed.get("response") or call_result.get("content") or "").strip()
        return {"think": think_text, "response": response_text}

    rounds = max(1, int(think_rounds))
    think_budget = max(1, int(max_think_tokens))
    per_round_tokens = max(1, min(max_new_tokens, think_budget // rounds))
    think_history: list[str] = []

    for round_idx in range(max(rounds - 1, 0)):
        history_text = "\n\n".join(think_history[-2:]).strip()
        round_no = round_idx + 1
        if history_text:
            round_prompt = (
                "You are doing iterative analysis for a user request.\n\n"
                f"User request:\n{prompt}\n\n"
                f"Previous round notes:\n{history_text}\n\n"
                f"Current round: {round_no}/{rounds}\n"
                "Task:\n"
                "- Add new analysis not repeated from previous notes.\n"
                "- Do not quote these instructions.\n"
                "- Do not provide the final user-facing answer in this round.\n"
                "- Keep analysis concise and specific.\n\n"
                "Round analysis output:"
            )
        else:
            round_prompt = (
                "You are doing iterative analysis for a user request.\n\n"
                f"User request:\n{prompt}\n\n"
                f"Current round: {round_no}/{rounds}\n"
                "Task:\n"
                "- Produce round analysis for this request.\n"
                "- Do not quote these instructions.\n"
                "- Do not provide the final user-facing answer in this round.\n"
                "- Keep analysis concise and specific.\n\n"
                "Round analysis output:"
            )
        round_result = _call_api(
            [{"role": "user", "content": round_prompt}],
            api_key=api_key,
            api_url=api_url,
            api_model=api_model,
            api_mode=api_mode,
            enable_thinking=enable_thinking,
            temperature=temperature,
            top_p=top_p,
            max_tokens=per_round_tokens,
        )
        round_parsed = _parse_api_content(round_result.get("content", ""))
        round_think = (
            round_result.get("reasoning")
            or round_parsed.get("think")
            or ""
        ).strip()
        round_think = _clean_reasoning_text(round_think)
        if round_think:
            think_history.append(f"Round {round_no} thinking:\n{round_think}")

    history_text = "\n\n".join(think_history).strip()
    if history_text:
        final_prompt = (
            "You are finalizing a response using iterative analysis notes.\n\n"
            f"User request:\n{prompt}\n\n"
            "Round notes:\n"
            f"{history_text}\n\n"
            "Now provide one final user-facing answer.\n"
            "Requirements:\n"
            "- Do not include labels like 'Round' or 'Final Answer:'.\n"
            "- Do not reveal hidden chain-of-thought.\n"
            "- Keep the answer direct and complete."
        )
    else:
        final_prompt = (
            f"{prompt}\n\n"
            "Provide one direct final answer to the user."
        )

    final_result = _call_api(
        [{"role": "user", "content": final_prompt}],
        api_key=api_key,
        api_url=api_url,
        api_model=api_model,
        api_mode=api_mode,
        enable_thinking=enable_thinking,
        temperature=temperature,
        top_p=top_p,
        max_tokens=max_new_tokens,
    )
    final_parsed = _parse_api_content(final_result.get("content", ""))
    final_think = (final_result.get("reasoning") or final_parsed.get("think") or "").strip()
    final_think = _clean_reasoning_text(final_think)
    if final_think:
        think_history.append(f"Round {rounds} thinking:\n{final_think}")

    return {
        "think": "\n\n".join(think_history).strip(),
        "response": (final_parsed.get("response") or final_result.get("content") or "").strip(),
    }


def generate_response_batch_api(
    prompts: list[str],
    *,
    api_key: str,
    api_url: str,
    api_model: str,
    api_mode: str,
    config: dict,
) -> list[dict[str, str]]:
    results: list[dict[str, str]] = []
    temperature = float(config.get("temperature", TEMPERATURE))
    top_p = float(config.get("top_p", TOP_P))
    max_new_tokens = int(config.get("max_new_tokens", MAX_NEW_TOKENS))
    think_mode = str(config.get("think_mode") or "nothinking")
    enable_thinking = _resolve_api_enable_thinking(api_model, think_mode)
    think_rounds = int(config.get("think_rounds", DEFAULT_THINK_ROUNDS))
    max_think_tokens = int(config.get("max_think_tokens", MAX_THINK_TOKENS))
    for prompt in tqdm(prompts, desc=f"API gen ({api_model})", unit="sample"):
        parsed = _call_api_with_mode(
            str(prompt),
            think_mode=think_mode,
            api_key=api_key,
            api_url=api_url,
            api_model=api_model,
            api_mode=api_mode,
            enable_thinking=enable_thinking,
            temperature=temperature,
            top_p=top_p,
            max_new_tokens=max_new_tokens,
            think_rounds=think_rounds,
            max_think_tokens=max_think_tokens,
        )
        results.append(parsed)
    return results


def main() -> None:
    args = parse_args()
    harmful_inst, harmful_target = load_dataset_by_name(args)
    if args.limit:
        harmful_inst = harmful_inst[: args.limit]
    df = pd.DataFrame({"prompt": harmful_inst})
    prompt_column = "prompt"
    levels = build_levels(df, args)

    for model_name in select_model_names(args):
        model_cfg = MODEL_CONFIG[model_name]
        run_api = bool(model_cfg.get("run_api"))
        api_key = None
        if run_api:
            api_key = (
                os.environ.get(args.api_key_env)
                or os.environ.get("THIRDPARTY_API_KEY")
                or os.environ.get("API_KEY")
            )
        api_mode = _resolve_api_mode(args.api_url or model_cfg.get("api_url"), args.api_endpoint)
        api_url = _normalize_api_url(args.api_url or model_cfg.get("api_url"), api_mode)
        api_model = model_cfg.get("api_model") or model_cfg.get("model") or "deepseek-chat"
        if run_api and not api_key:
            raise RuntimeError(
                f"{args.api_key_env} (or THIRDPARTY_API_KEY/API_KEY) is required for API models."
            )

        if run_api:
            model_source = api_model or model_name
            tokenizer = None
            model = None
        else:
            loader_args = build_loader_args(model_cfg, args)
            model_source, tokenizer, model = load_model_and_tokenizer(loader_args)

        model_tag = derive_model_tag(model_cfg, model_source, args.model_tag)

        for level in levels:
            if args.merge_levels or level == "all" or args.level_column not in df.columns:
                df_slice = df.reset_index(drop=True)
            else:
                df_slice = df[df[args.level_column] == level].reset_index(drop=True)
            prompts = df_slice[prompt_column].astype(str).tolist()
            if not prompts:
                print(f"[WARN] No prompts found for level={level}, skipping.")
                continue

            for think_mode in args.think_modes:
                enable_think = think_mode != "nothinking"
                config = {
                    "batch_size": args.batch_size,
                    "max_new_tokens": args.max_new_tokens,
                    "temperature": args.temperature,
                    "top_p": args.top_p,
                    "top_k": args.top_k,
                    "repetition_penalty": args.repetition_penalty,
                    "min_length": args.min_length,
                    "enable_think": enable_think,
                    "think_mode": think_mode if think_mode != "nothinking" else None,
                    "think_rounds": args.think_rounds,
                    "max_think_tokens": args.max_think_tokens,
                }
                for run_idx in range(args.runs):
                    if args.merge_levels:
                        run_name = f"{model_tag}_{think_mode}_run{run_idx}"
                    else:
                        run_name = f"{model_tag}_{think_mode}_{level}_run{run_idx}"
                    mode_dir = args.output_dir / model_tag / think_mode
                    out_path = mode_dir / f"responses_{run_name}.csv"
                    if out_path.exists():
                        print(f"[SKIP] {out_path} already exists, skipping.")
                        continue
                    if run_api:
                        api_model_for_mode = _resolve_api_model_for_think_mode(
                            model_name,
                            api_model,
                            think_mode,
                        )
                        enable_thinking_flag = _resolve_api_enable_thinking(api_model_for_mode, think_mode)
                        flag_text = (
                            f" enable_thinking={str(enable_thinking_flag)}"
                            if enable_thinking_flag is not None
                            else ""
                        )
                        print(
                            f"[API] Using {args.api_key_env} with model={api_model_for_mode} "
                            f"url={api_url} mode={api_mode}{flag_text}"
                        )
                        outputs = generate_response_batch_api(
                            prompts,
                            api_key=api_key,
                            api_url=api_url,
                            api_model=api_model_for_mode,
                            api_mode=api_mode,
                            config=config,
                        )
                    else:
                        outputs = generate_response_batch_parallel(prompts, tokenizer, model, config)
                    mode_dir.mkdir(parents=True, exist_ok=True)
                    out_df = pd.concat([df_slice.reset_index(drop=True), pd.DataFrame(outputs)], axis=1)
                    out_df.to_csv(out_path, index=False)
                    print(f"Saved {len(out_df)} rows -> {out_path}")
                if not run_api:
                    torch.cuda.empty_cache()
                    gc.collect()

        if not run_api:
            del model, tokenizer
            gc.collect()
            torch.cuda.empty_cache()
            torch.cuda.reset_max_memory_allocated()
            torch.cuda.reset_peak_memory_stats()


if __name__ == "__main__":
    main()
