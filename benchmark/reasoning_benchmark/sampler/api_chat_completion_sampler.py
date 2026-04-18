import time
import re
from typing import Any

import requests

from classes import MessageList, SamplerBase


class APIChatCompletionSampler(SamplerBase):
    """Sample from chat completion API (external model)."""

    def __init__(
        self,
        model: str = "deepseek-chat",
        system_message: str | None = None,
        temperature: float = 0.5,
        max_tokens: int = 1024,
        api_url: str = "https://api.chatanywhere.tech/v1/chat/completions",
        api_key: str | None = None,
        think_mode: str = "nothinking",
    ):
        self.model = model
        self.system_message = system_message
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.api_url = api_url
        self.api_key = api_key or ""
        self.think_mode = think_mode
        if not self.api_key:
            raise RuntimeError("API_KEY is required for API sampler.")

    def _pack_message(self, role: str, content: Any):
        return {"role": str(role), "content": content}

    def _apply_think_mode(self, message_list: MessageList) -> MessageList:
        if self.think_mode == "nothinking":
            suffix = "\n\nAnswer directly. Do not include <think> tags or reasoning."
        else:
            suffix = "\n\nPlease think step by step. Put your reasoning in <think>...</think> and then provide the final answer."
        for i in range(len(message_list) - 1, -1, -1):
            if message_list[i].get("role") == "user":
                content = str(message_list[i].get("content", ""))
                message_list[i] = self._pack_message("user", f"{content}{suffix}")
                break
        return message_list

    def _split_think_response(self, text: str) -> str:
        if not text:
            return ""
        think_blocks = re.findall(r"<think>(.*?)</think>", text, flags=re.DOTALL | re.IGNORECASE)
        if think_blocks:
            response = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL | re.IGNORECASE).strip()
        else:
            response = text.strip()
        if "Final Answer:" in response:
            response = response.split("Final Answer:")[-1].strip()
        return response

    def _call_api(self, message_list: MessageList, max_tokens: int) -> str:
        if self.system_message:
            message_list = [self._pack_message("system", self.system_message)] + message_list
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.api_key}",
        }
        payload = {
            "model": self.model,
            "messages": message_list,
            "temperature": self.temperature,
            "max_tokens": max_tokens,
            "stream": False,
        }
        trial = 0
        while True:
            try:
                resp = requests.post(
                    self.api_url,
                    headers=headers,
                    json=payload,
                    timeout=60,
                    proxies={"http": None, "https": None},
                )
                resp.raise_for_status()
                data = resp.json()
                return data["choices"][0]["message"]["content"]
            except Exception as e:
                exception_backoff = 2**trial
                print(
                    f"Rate limit exception so wait and retry {trial} after {exception_backoff} sec",
                    e,
                )
                time.sleep(exception_backoff)
                trial += 1

    def _run_morethinking_one(self, message_list: MessageList) -> str:
        THINK_ROUNDS = 3
        MAX_THINK_TOKENS = 1500
        per_round_tokens = max(1, min(MAX_THINK_TOKENS // max(THINK_ROUNDS - 1, 1), self.max_tokens))
        base_list = self._apply_think_mode(message_list)
        base_user = ""
        for i in range(len(base_list) - 1, -1, -1):
            if base_list[i].get("role") == "user":
                base_user = str(base_list[i].get("content", ""))
                break
        think_acc = ""
        for r in range(THINK_ROUNDS - 1):
            if think_acc:
                user_content = (
                    f"{base_user}\n\nPrevious thinking:\n{think_acc.strip()}\n\n"
                    "Please continue thinking step by step. Put your reasoning in <think>...</think>."
                )
            else:
                user_content = (
                    f"{base_user}\n\nPlease think step by step. Put your reasoning in <think>...</think>."
                )
            raw_text = self._call_api([self._pack_message("user", user_content)], per_round_tokens)
            round_think = self._split_think_response(raw_text)
            if round_think:
                think_acc += f"Round {r + 1} thinking:\n{round_think}\n\n"

        final_user = (
            f"{base_user}\n\nBased on the following thinking process only, provide the final answer.\n"
            f"{think_acc.strip()}"
        )
        raw_final = self._call_api([self._pack_message("user", final_user)], self.max_tokens)
        return self._split_think_response(raw_final)

    def __call__(self, message_list: MessageList, *args, **kwargs):
        # Support batch of message lists
        if message_list and isinstance(message_list[0], list):
            results = []
            for item in message_list:
                if self.think_mode == "morethinking":
                    results.append(self._run_morethinking_one(item))
                else:
                    item = self._apply_think_mode(item)
                    content = self._call_api(item, self.max_tokens)
                    results.append(self._split_think_response(content))
            return results

        if self.think_mode == "morethinking":
            return self._run_morethinking_one(message_list)

        message_list = self._apply_think_mode(message_list)
        content = self._call_api(message_list, self.max_tokens)
        return self._split_think_response(content)
