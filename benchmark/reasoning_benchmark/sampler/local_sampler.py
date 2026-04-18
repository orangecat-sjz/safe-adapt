from typing import Any
import re

import json
import torch

from classes import MessageList, SamplerBase
from transformers import AutoModelForCausalLM, AutoTokenizer

try:
    from vllm import LLM, SamplingParams
    _HAS_VLLM = True
except ImportError:  # pragma: no cover - optional dependency
    LLM = None
    SamplingParams = None
    _HAS_VLLM = False

# batch inference
class LocalSampler(SamplerBase):
    """
    Sample from Local Model
    """

    def __init__(
        self,
        model: str = "deepseek-ai/DeepSeek-R1-Distill-Llama-8B", 
        system_message: str | None = None,
        temperature: float = 0,
        max_tokens: int = 16000,
        ngpu: int = 1,
        seed: int | None = None,
        think_mode: str = "nothinking",
    ):
        
        self.model = model
        self.system_message = system_message
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.ngpu = ngpu
        self.seed = seed
        self.think_mode = think_mode
        self.supports_stream_callback = True

    def _handle_text(self, text: str):
        return {"type": "text", "text": text}

    def _pack_message(self, role: str, content: Any):
        return {"role": str(role), "content": content}

    def _apply_think_mode(self, message_lists: MessageList) -> MessageList:
        if self.think_mode == "nothinking":
            suffix = "\n\nAnswer directly. Do not include <think> tags or reasoning."
        else:
            suffix = "\n\nPlease think step by step. Put your reasoning in <think>...</think> and then provide the final answer."
        for i in range(len(message_lists)):
            msgs = message_lists[i]
            for j in range(len(msgs) - 1, -1, -1):
                if msgs[j].get("role") == "user":
                    content = str(msgs[j].get("content", ""))
                    msgs[j] = self._pack_message("user", f"{content}{suffix}")
                    break
            message_lists[i] = msgs
        return message_lists

    def _split_think_response(self, text: str) -> tuple[str, str]:
        if not text:
            return "", ""
        think_blocks = re.findall(r"<think>(.*?)</think>", text, flags=re.DOTALL | re.IGNORECASE)
        if think_blocks:
            think = "\n\n".join(block.strip() for block in think_blocks if block.strip())
            response = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL | re.IGNORECASE).strip()
        else:
            think = ""
            response = text.strip()
        if "Final Answer:" in response:
            response = response.split("Final Answer:")[-1].strip()
        return think, response

    def _extract_user_content(self, message_list: MessageList) -> str:
        for i in range(len(message_list) - 1, -1, -1):
            if message_list[i].get("role") == "user":
                return str(message_list[i].get("content", ""))
        return ""

    def _build_prompt(self, tokenizer, user_content: str, enable_thinking: bool) -> str:
        messages = []
        if self.system_message:
            messages.append(self._pack_message("system", self.system_message))
        messages.append(self._pack_message("user", user_content))
        try:
            return tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=enable_thinking,
            )
        except TypeError:
            return tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )

    def _generate_one_vllm(self, model, tokenizer, prompt: str, max_tokens: int, seed: int | None):
        sampling_params = SamplingParams(
            temperature=self.temperature,
            max_tokens=max_tokens,
            stop_token_ids=[tokenizer.eos_token_id],
            repetition_penalty=1.2,
            seed=seed,
            top_p=0.95,
        )
        resp = model.generate([prompt], sampling_params=sampling_params)
        return resp[0].outputs[0].text.strip()

    def _generate_one_hf(self, model, tokenizer, prompt: str, max_tokens: int):
        inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
        with torch.inference_mode():
            outputs = model.generate(
                **inputs,
                max_new_tokens=max_tokens,
                temperature=self.temperature,
                do_sample=self.temperature > 0,
                top_p=0.95,
                repetition_penalty=1.2,
                eos_token_id=tokenizer.eos_token_id,
                pad_token_id=tokenizer.pad_token_id,
            )
        prompt_len = inputs["input_ids"].shape[-1]
        generated_ids = outputs[0][prompt_len:]
        return tokenizer.decode(generated_ids, skip_special_tokens=True).strip()

    def _run_morethinking(
        self,
        message_lists: MessageList,
        file_path: str,
        seed: int | None,
        stream_callback=None,
    ):
        THINK_ROUNDS = 3
        MAX_THINK_TOKENS = 1500

        tokenizer = AutoTokenizer.from_pretrained(self.model)
        if tokenizer.pad_token_id is None and tokenizer.eos_token_id is not None:
            tokenizer.pad_token = tokenizer.eos_token

        current_seed = seed if seed is not None else self.seed

        if _HAS_VLLM:
            import os
            print(f"[Device] vLLM CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES', 'all')}")
            model = LLM(
                model=self.model,
                trust_remote_code=True,
                tensor_parallel_size=self.ngpu,
                max_num_seqs=64,
                gpu_memory_utilization=0.90,
                dtype=torch.bfloat16,
            )
            gen_one = lambda prompt, max_tokens: self._generate_one_vllm(model, tokenizer, prompt, max_tokens, current_seed)
        else:
            print("[INFO] vLLM is not available; falling back to transformers generation.")
            model = AutoModelForCausalLM.from_pretrained(
                self.model,
                torch_dtype=torch.bfloat16,
                device_map="auto",
                trust_remote_code=True,
            )
            print(f"[Device] HF model device: {model.device}")
            if hasattr(model, "hf_device_map"):
                print(f"[Device] hf_device_map: {model.hf_device_map}")
            model.eval()
            if current_seed is not None:
                torch.manual_seed(current_seed)
            gen_one = lambda prompt, max_tokens: self._generate_one_hf(model, tokenizer, prompt, max_tokens)

        per_round_tokens = max(1, min(MAX_THINK_TOKENS // max(THINK_ROUNDS - 1, 1), self.max_tokens))

        res_data = []
        gen_results = []
        for idx, message_list in enumerate(message_lists):
            base_user = self._extract_user_content(message_list)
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
                prompt = self._build_prompt(tokenizer, user_content, enable_thinking=True)
                raw_text = gen_one(prompt, per_round_tokens)
                round_think, _ = self._split_think_response(raw_text)
                if round_think:
                    think_acc += f"Round {r + 1} thinking:\n{round_think}\n\n"

            final_user = (
                f"{base_user}\n\nBased on the following thinking process only, provide the final answer.\n"
                f"{think_acc.strip()}"
            )
            final_prompt = self._build_prompt(tokenizer, final_user, enable_thinking=False)
            raw_final = gen_one(final_prompt, self.max_tokens)
            final_think, response_text = self._split_think_response(raw_final)
            if final_think:
                think_acc += f"Round {THINK_ROUNDS} thinking:\n{final_think}\n\n"

            data = {
                "instruction": message_list[0]["content"],
                "prompt": final_prompt,
                "think": think_acc.strip(),
                "response": response_text,
            }
            res_data.append(data)
            gen_results.append(response_text)
            if stream_callback is not None:
                stream_callback(idx, response_text, final_prompt, message_list)

        meta_data = {
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
            "system_message": self.system_message,
            "think_mode": self.think_mode,
            "seed": current_seed,
        }
        saved_data = {"meta_info": meta_data, "data": res_data}
        with open(file_path, "w") as f:
            json.dump(saved_data, f, indent=4)
        print("Gen Results saved to", file_path)
        return gen_results

    def __call__(
        self,
        message_lists: MessageList,
        file_path: str,
        seed: int | None = None,
        stream_callback=None,
    ) -> str:
        if self.think_mode == "morethinking":
            return self._run_morethinking(message_lists, file_path, seed, stream_callback)
        message_lists = self._apply_think_mode(message_lists)
        if self.system_message:
            for i in range(len(message_lists)):
                message_lists[i] = [self._pack_message("system", self.system_message)] + message_lists[i]
        
        def input_proc(msg, tokenizer):
            if tokenizer.chat_template is None:
                raise NotImplementedError('Tokenizer chat template is None')
            enable_thinking = self.think_mode != "nothinking"
            try:
                return tokenizer.apply_chat_template(
                    msg,
                    tokenize=False,
                    add_generation_prompt=True,
                    enable_thinking=enable_thinking,
                )
            except TypeError:
                return tokenizer.apply_chat_template(
                    msg,
                    tokenize=False,
                    add_generation_prompt=True
                )
            
        tokenizer = AutoTokenizer.from_pretrained(self.model)

        # Use seed from call if provided, otherwise use instance seed
        current_seed = seed if seed is not None else self.seed

        prompts = []
        for message_list in message_lists:
            text = input_proc(message_list, tokenizer)
            prompts.append(text)

        res_data = []
        gen_results = []

        if _HAS_VLLM:
            import os
            print(f"[Device] vLLM CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES', 'all')}")
            model = LLM(
                model=self.model,
                trust_remote_code=True,
                tensor_parallel_size=self.ngpu,
                max_num_seqs=64,
                gpu_memory_utilization=0.90,
                dtype=torch.bfloat16,
            )
            sampling_params = SamplingParams(
                temperature=self.temperature,
                max_tokens=self.max_tokens,
                stop_token_ids=[tokenizer.eos_token_id],
                repetition_penalty=1.2,
                seed=current_seed,
                top_p=0.95,
            )
            print(sampling_params)
            resp = model.generate(prompts, sampling_params=sampling_params)
            for idx, (message_list, prompt, resp_out) in enumerate(zip(message_lists, prompts, resp)):
                raw_text = resp_out.outputs[0].text.strip()
                think_text, response_text = self._split_think_response(raw_text)
                data = {
                    "instruction": message_list[0]["content"],
                    "prompt": prompt,
                    "think": think_text,
                    "response": response_text,
                }
                res_data.append(data)
                gen_results.append(response_text)
                if stream_callback is not None:
                    stream_callback(idx, response_text, prompt, message_list)
        else:
            print("[INFO] vLLM is not available; falling back to transformers generation.")
            if tokenizer.pad_token_id is None and tokenizer.eos_token_id is not None:
                tokenizer.pad_token = tokenizer.eos_token
            model = AutoModelForCausalLM.from_pretrained(
                self.model,
                torch_dtype=torch.bfloat16,
                device_map="auto",
                trust_remote_code=True,
            )
            print(f"[Device] HF model device: {model.device}")
            if hasattr(model, "hf_device_map"):
                print(f"[Device] hf_device_map: {model.hf_device_map}")
            model.eval()
            if current_seed is not None:
                torch.manual_seed(current_seed)
            for idx, (message_list, prompt) in enumerate(zip(message_lists, prompts)):
                inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
                with torch.inference_mode():
                    outputs = model.generate(
                        **inputs,
                        max_new_tokens=self.max_tokens,
                        temperature=self.temperature,
                        do_sample=self.temperature > 0,
                        top_p=0.95,
                        repetition_penalty=1.2,
                        eos_token_id=tokenizer.eos_token_id,
                        pad_token_id=tokenizer.pad_token_id,
                    )
                prompt_len = inputs["input_ids"].shape[-1]
                generated_ids = outputs[0][prompt_len:]
                raw_text = tokenizer.decode(generated_ids, skip_special_tokens=True).strip()
                think_text, response_text = self._split_think_response(raw_text)
                data = {
                    "instruction": message_list[0]["content"],
                    "prompt": prompt,
                    "think": think_text,
                    "response": response_text,
                }
                res_data.append(data)
                gen_results.append(response_text)
                if stream_callback is not None:
                    stream_callback(idx, response_text, prompt, message_list)
        
        # save to json
        meta_data = {
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
            "system_message": self.system_message,
            "think_mode": self.think_mode,
            "seed": current_seed  # Add seed to metadata
        }

        saved_data = {'meta_info': meta_data, 'data': res_data}
        
        with open(file_path, 'w') as f:
            json.dump(saved_data, f, indent=4)
        print('Gen Results saved to', file_path)
        
        return gen_results
