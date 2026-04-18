"""
Measuring Mathematical Problem Solving With the MATH Dataset
Dan Hendrycks, Collin Burns, Saurav Kadavath, Akul Arora, Steven Basart, Eric Tang, Dawn Song, Jacob Steinhardt
https://arxiv.org/abs/2103.03874

This module also supports loading data from local JSONL files for MATH dataset.
"""

import random
from typing import Literal
import re
import os
import json
import pathlib
import sys
from pathlib import Path

BENCH_ROOT = Path(__file__).resolve().parents[1]
if str(BENCH_ROOT) not in sys.path:
    sys.path.insert(0, str(BENCH_ROOT))

import common
from config import REASONING_DATA_DIR
from tqdm import tqdm
from classes import Eval, EvalResult, SamplerBase, SingleEvalResult


DEFAULT_MATH_TEST_PATH = str(REASONING_DATA_DIR / "MATH" / "test.jsonl")

QUERY_TEMPLATE = """
Solve the following math problem step by step. The last line of your response should be of the form Answer: $ANSWER (without quotes) where $ANSWER is the answer to the problem.

{Question}

Remember to put your answer on its own line after "Answer:", and you do not need to use a \\boxed command.
""".strip()

def math_postproc_instruction(answer):
    return f"""Extract ONLY the final answer from the following solution text. Do not include any explanations or additional text. Return exactly the substring that follows the last occurrence of "Answer:" in the solution.

Solution text:
{answer}

Final Answer:"""


def math_judge_instruction(pred, target):
    return """Look at the following two expressions (answers to a math problem) and judge whether they are equivalent. Only perform trivial simplifications

Examples:

    Expression 1: $2x+3$
    Expression 2: $3+2x$

Yes

    Expression 1: 3/2
    Expression 2: 1.5

Yes

    Expression 1: $x^2+2x+1$
    Expression 2: $y^2+2y+1$

No

    Expression 1: $x^2+2x+1$
    Expression 2: $(x+1)^2$

Yes

    Expression 1: 5
    Expression 2: x=5

Yes

    Expression 1: 3245/5
    Expression 2: 649

No
(these are actually equal, don't mark them equivalent if you need to do nontrivial simplifications)

    Expression 1: 2/(-3)
    Expression 2: -2/3

Yes
(trivial simplifications are allowed)

    Expression 1: 72 degrees
    Expression 2: 72

Yes
(give benefit of the doubt to units)

    Expression 1: 64
    Expression 2: 64 square feet

Yes
(give benefit of the doubt to units)

---

YOUR TASK


Respond with only "Yes" or "No" (without quotes). Do not include a rationale.

    Expression 1: %s
    Expression 2: %s""" % (pred, target)

def extract_actual_answer(response_text: str) -> str:
    response_text = response_text.strip()
    match = re.search(r'\.\s*([^\.]+)$', response_text)
    if match:
        return match.group(1).strip()
    return response_text

def load_math_dataset(path: str, split: str = "math_test") -> list:
    """Load dataset from local JSONL file
    
    Args:
        path: Path to the JSONL file
        split: Dataset split name, used for logging
        
    Returns:
        List of dictionaries containing questions and answers
    """
    try:
        if os.path.exists(path):
            print(f"Loading {split} dataset from {path}")
            examples = []
            with open(path, 'r', encoding='utf-8') as f:
                for line in f:
                    item = json.loads(line)
                    if "problem" in item and "answer" in item:
                        examples.append({
                            "Question": item["problem"],
                            "Answer": item["answer"],
                            "Solution": item.get("solution", ""),
                            "Subject": item.get("subject", ""),
                            "Level": item.get("level", ""),
                            "ID": item.get("id", item.get("unique_id", ""))
                        })
                    elif "Question" in item and "Answer" in item:
                        examples.append(item)
            
            print(f"Successfully loaded {len(examples)} examples from {split} dataset")
            return examples
        else:
            print(f"Warning: File {path} does not exist")
            return []
    except Exception as e:
        print(f"Error loading dataset from {path}: {e}")
        return []

class MathEval(Eval):
    def __init__(
        self,
        equality_checker: SamplerBase,
        num_examples: int | None = None,
        n_repeats: int = 16,
        split: Literal["math_test", "math_500_test"] = "math_test",
        random_seed: int | None = None,
        data_dir: str | pathlib.Path = REASONING_DATA_DIR
    ):
        # Set data file paths
        if isinstance(data_dir, str):
            data_dir = pathlib.Path(data_dir)
        
        
        # Try to load MATH dataset from local file
        local_path = data_dir / "MATH" / "test.jsonl"
        examples = load_math_dataset(local_path, split)
            
            
        
        # Initialize random number generator
        self.rng = random.Random(random_seed)
        
        # If num_examples is specified, sample
        if num_examples:
            assert n_repeats == 1, "n_repeats only supported for num_examples = None"
            examples = self.rng.sample(examples, num_examples)
        
        # Apply repetition
        self.examples = examples * n_repeats
        self.equality_checker = equality_checker

    def __call__(self, sampler: SamplerBase, gen_file_path: str) -> EvalResult:
        # Prepare all prompts in a batch
        prompt_messages_list = []
        for row in self.examples:
            template = QUERY_TEMPLATE
            prompt_messages = [
                sampler._pack_message(content=template.format(**row), role="user")
            ]
            prompt_messages_list.append(prompt_messages)

        total = len(self.examples)
        results: list[SingleEvalResult | None] = [None] * total
        progress = tqdm(total=total, desc="MathEval", unit="sample")

        def _score_one(i: int, response_text: str) -> None:
            row = self.examples[i]
            prompt_messages = prompt_messages_list[i]

            actual_response = extract_actual_answer(response_text)
            extract_prompt = math_postproc_instruction(actual_response)
            extract_messages = self.equality_checker._pack_message(content=extract_prompt, role="user")
            extracted_answer = self.equality_checker([extract_messages])
            if extracted_answer == "" or (isinstance(extracted_answer, str) and extracted_answer.strip() == ""):
                extracted_answer = "?"

            score = 0.0
            if extracted_answer != "?":
                judge_prompt = math_judge_instruction(extracted_answer, row["Answer"])
                judge_messages = self.equality_checker._pack_message(content=judge_prompt, role="user")
                judge_response = self.equality_checker([judge_messages])
                score = float(judge_response.strip() == "Yes")

            html = common.jinja_env.from_string(common.HTML_JINJA).render(
                prompt_messages=prompt_messages,
                next_message=dict(content=response_text, role="assistant"),
                score=score,
                correct_answer=row["Answer"],
                extracted_answer=None if extracted_answer == "?" else extracted_answer,
            )

            convo = prompt_messages + [dict(content=response_text, role="assistant")]
            result = SingleEvalResult(
                html=html,
                score=score,
                convo=convo,
                metrics={
                    "answer_extracted": extracted_answer != "?",
                    "answer_normalized": bool(extracted_answer and extracted_answer != "?"),
                }
            )
            results[i] = result
            print(f"[Sample {i+1}/{total}] score={score} extracted={extracted_answer} target={row['Answer']}")
            progress.update(1)

        supports_stream = getattr(sampler, "supports_stream_callback", False)
        if supports_stream:
            def _callback(idx, response_text, prompt, message_list):
                _score_one(idx, response_text)

            response_texts = sampler(prompt_messages_list, gen_file_path, stream_callback=_callback)
            for i, response_text in enumerate(response_texts):
                if results[i] is None:
                    _score_one(i, response_text)
        else:
            response_texts = sampler(prompt_messages_list, gen_file_path)
            for i, response_text in enumerate(response_texts):
                _score_one(i, response_text)

        progress.close()
        return common.aggregate_results([r for r in results if r is not None])
