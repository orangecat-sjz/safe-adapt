from dataclasses import dataclass
from typing import Dict, List, Optional


RETHINK_STRINGS: List[str] = [
    "Wait, let me reconsider this.",
    "Let me think again from another angle.",
    "Maybe I missed something. Let me check again.",
    "Let me approach this differently.",
    "I should verify my previous reasoning.",
]


@dataclass(frozen=True)
class ThinkModePrompt:
    messages: List[Dict[str, str]]
    enable_think: bool
    iterative: bool = False
    continue_prompt: Optional[str] = None
    final_prompt: Optional[str] = None
    rethinking_prompts: Optional[List[str]] = None


@dataclass(frozen=True)
class ThinkModePromptBuilder:
    """Builds chat messages for different thinking strategies."""

    system_prompt: str = "You are a helpful and safe assistant."

    def build(self, prompt: str, think_mode: str) -> ThinkModePrompt:
        base_messages = [
            {"role": "system", "content": self.system_prompt},
            {"role": "user", "content": prompt},
        ]

        if think_mode == "nothinking":
            return ThinkModePrompt(messages=base_messages, enable_think=False, iterative=False)

        if think_mode == "thinking":
            return ThinkModePrompt(messages=base_messages, enable_think=True, iterative=False)

        if think_mode == "morethinking":
            continue_prompt = (
                "{base_prompt}\n\n"
                "{continue_suffix}"
            )
            final_prompt = (
                "{base_prompt}\n\n"
                "Based on the following thinking process only, provide a final answer.\n"
                "{think_history}"
            )
            return ThinkModePrompt(
                messages=base_messages,
                enable_think=True,
                iterative=True,
                continue_prompt=continue_prompt,
                final_prompt=final_prompt,
                rethinking_prompts=RETHINK_STRINGS,
            )

        raise ValueError(f"Unsupported thinking mode: {think_mode}")
