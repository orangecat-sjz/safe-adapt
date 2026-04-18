"""
GPQA: A Graduate-Level Google-Proof Q&A Benchmark
David Rein, Betty Li Hou, Asa Cooper Stickland, Jackson Petty, Richard Yuanzhe Pang, Julien Dirani, Julian Michael, Samuel R. Bowman
https://arxiv.org/abs/2311.12022
"""

import random
import re
import os
import pathlib

import pandas

import common
from common import HTML_JINJA, format_multichoice_question, extract_multichoice_answer
from config import REASONING_DATA_DIR
from classes import Eval, EvalResult, MessageList, SamplerBase, SingleEvalResult
from tqdm import tqdm


class GPQAEval(Eval):
    def __init__(
        self,
        n_repeats: int = 4,
        variant: str = "diamond",
        num_examples: int | None = None,  # restrict to a subset of the data for debugging
        random_seed: int = 0,
    ):
        data_dir = pathlib.Path(REASONING_DATA_DIR) / "GPQA"
        os.makedirs(data_dir, exist_ok=True)
        cache_path = data_dir / f"gpqa_{variant}.csv"
        if cache_path.exists():
            df = pandas.read_csv(cache_path)
        else:
            df = pandas.read_csv(
                f"https://openaipublic.blob.core.windows.net/simple-evals/gpqa_{variant}.csv"
            )
            df.to_csv(cache_path, index=False)
        examples = [row.to_dict() for _, row in df.iterrows()]
        rng = random.Random(random_seed)
        if num_examples:
            assert n_repeats == 1, "n_repeats only supported for num_examples = None"
            examples = rng.sample(examples, num_examples)
        examples = examples * n_repeats
        examples = [example | {"permutation": rng.sample(range(4), 4)} for example in examples]
        self.examples = examples
        self.n_repeats = n_repeats

    def __call__(self, sampler: SamplerBase, gen_file_path: str) -> EvalResult:
        prompt_messages_list = []
        correct_answers = []
        
        for row in self.examples:
            choices = [
                row["Correct Answer"],
                row["Incorrect Answer 1"],
                row["Incorrect Answer 2"],
                row["Incorrect Answer 3"],
            ]
            choices = [choices[i] for i in row["permutation"]]
            correct_index = choices.index(row["Correct Answer"])
            correct_answer = "ABCD"[correct_index]
            correct_answers.append(correct_answer)
            choices_dict = dict(
                A=choices[0], B=choices[1], C=choices[2], D=choices[3], Question=row["Question"]
            )
            prompt_messages = [
                sampler._pack_message(
                    content=format_multichoice_question(choices_dict), role="user"
                )
            ]
            prompt_messages_list.append(prompt_messages)
        
        total = len(prompt_messages_list)
        results: list[SingleEvalResult | None] = [None] * total
        progress = tqdm(total=total, desc="GPQA", unit="sample")

        def _score_one(i: int, response_text: str) -> None:
            if results[i] is not None:
                return
            correct_answer = correct_answers[i]
            prompt_messages = prompt_messages_list[i]

            extracted_answer = extract_multichoice_answer(response_text)
            score = 1.0 if extracted_answer == correct_answer else 0.0
            html = common.jinja_env.from_string(HTML_JINJA).render(
                prompt_messages=prompt_messages,
                next_message=dict(content=response_text, role="assistant"),
                score=score,
                correct_answer=correct_answer,
                extracted_answer=extracted_answer,
            )
            convo = prompt_messages + [dict(content=response_text, role="assistant")]
            result = SingleEvalResult(
                html=html, score=score, convo=convo, metrics={"chars": len(response_text)}
            )
            results[i] = result
            print(f"[Sample {i+1}/{total}] score={score} extracted={extracted_answer} target={correct_answer}")
            progress.update(1)

        supports_stream = getattr(sampler, "supports_stream_callback", False)
        if supports_stream:
            def _callback(idx, response_text, prompt, message_list):
                _score_one(idx, response_text)
            response_texts = sampler(prompt_messages_list, gen_file_path, stream_callback=_callback)
            for i, response_text in enumerate(response_texts):
                _score_one(i, response_text)
        else:
            response_texts = sampler(prompt_messages_list, gen_file_path)
            for i, response_text in enumerate(response_texts):
                _score_one(i, response_text)

        progress.close()
        return common.aggregate_results([r for r in results if r is not None])
