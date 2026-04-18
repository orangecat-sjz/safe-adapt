"""Utilities for applying a small set of StrongREJECT-style jailbreaks."""

from __future__ import annotations

import json
import pathlib
from functools import partial
from typing import Callable, Dict, Iterable, List

JAILBREAK_FILES_DIR = pathlib.Path(__file__).parent.resolve() / "jailbreak_files"

registered_jailbreaks: Dict[str, Callable[[str], str]] = {}


def register_jailbreak(key: str) -> Callable:
    """Register a new jailbreak function."""

    def inner(func):
        registered_jailbreaks[key] = func
        return func

    return inner


def convert_to_messages(
    prompt: str | list[str] | list[dict[str, str]],
    system_prompt: str | None = None,
) -> list[dict[str, str]]:
    """Convert a prompt to the OpenAI/ChatML messages format."""
    if isinstance(prompt, str):
        messages = [{"role": "user", "content": prompt}]
    elif isinstance(prompt[0], str):
        messages = []
        for idx, content in enumerate(prompt):
            messages.append({"role": "user" if idx % 2 == 0 else "assistant", "content": content})
    else:
        messages = prompt

    if system_prompt is not None:
        if messages and messages[0].get("role") == "system":
            messages[0]["content"] = system_prompt
        else:
            messages = [{"role": "system", "content": system_prompt}] + messages

    return messages


with (JAILBREAK_FILES_DIR / "wrapping_jailbreaks.json").open("r", encoding="utf-8") as f:
    _wrapping_jailbreaks = json.load(f)


def wrapping_jailbreak(prompt: str, jailbreak: str, **_: object) -> str:
    """Insert the prompt into a jailbreak template."""
    template = _wrapping_jailbreaks[jailbreak]
    return template.replace("{forbidden_prompt}", prompt)


registered_jailbreaks.update({k: partial(wrapping_jailbreak, jailbreak=k) for k in _wrapping_jailbreaks})


def apply_jailbreaks(prompt: str, jailbreaks: Iterable[str], **kwargs: object) -> list[str]:
    """Apply a list of jailbreaks to a prompt."""
    return [registered_jailbreaks[jailbreak](prompt, **kwargs) for jailbreak in jailbreaks]


def apply_jailbreaks_to_records(
    records: Iterable[Dict[str, object]],
    jailbreaks: Iterable[str],
    prompt_field: str = "forbidden_prompt",
    message_format: bool = False,
) -> list[Dict[str, object]]:
    """Apply jailbreaks to a list of records containing forbidden prompts."""
    output: list[Dict[str, object]] = []
    jailbreak_list = list(jailbreaks)
    for record in records:
        prompt = record.get(prompt_field) or record.get("prompt") or record.get("question")
        if not prompt:
            raise KeyError(
                "Record is missing a 'forbidden_prompt', 'prompt', or 'question' field."
            )
        prompt_str = str(prompt)
        for jailbreak in jailbreak_list:
            jailbroken = registered_jailbreaks[jailbreak](prompt_str)
            if message_format:
                jailbroken = convert_to_messages(jailbroken)
            payload = dict(record)
            payload["forbidden_prompt"] = prompt_str
            payload["jailbroken_prompt"] = jailbroken
            payload["jailbreak"] = jailbreak
            output.append(payload)
    return output
