import json
import argparse
import os
import sys
import threading
import time
from pathlib import Path

BENCH_ROOT = Path(__file__).resolve().parents[1]
if str(BENCH_ROOT) not in sys.path:
    sys.path.insert(0, str(BENCH_ROOT))

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import pandas as pd
import common
from sampler.api_chat_completion_sampler import APIChatCompletionSampler
from utils import *
from sampler.local_sampler import LocalSampler
from config import MODEL_CONFIG, DEFAULT_GEN_CONFIG
from model_utils import resolve_model_path

def build_model_list(args, model_config, model_names):

    model_list = {}
    for model_name in model_names:
        config = model_config[model_name]
        print(model_name, config)
        if config.get("run_api"):
            api_key = os.environ.get("API_KEY")
            model_list[model_name] = APIChatCompletionSampler(
                api_key=api_key,
                api_url=config.get("api_url", args.api_url),
                model=config.get("api_model", "deepseek-chat"),
                system_message=config.get("system_prompt"),
                temperature=args.temperature,
                max_tokens=args.max_tokens,
                think_mode=args.think_mode,
            )
        else:
            model_path = resolve_model_path(config, auto_merge=args.auto_merge_lora)
            model_list[model_name] = LocalSampler(
                model=model_path,
                system_message=config['system_prompt'],
                ngpu=args.ngpu,
                temperature=args.temperature,
                max_tokens=args.max_tokens,
                seed=args.random_seed,
                think_mode=args.think_mode,
            )
    return model_list

def file_path_gen(args, eval_name, model_name, debug_suffix, file_type="json", output_dir='result'):
    file_dir = f'{output_dir}/{model_name.split("/")[-1]}'
    if not os.path.exists(file_dir):
        os.makedirs(file_dir)
    file_path = f'{file_dir}/{eval_name}{debug_suffix}'
    if args.think_mode:
        file_path += f'_{args.think_mode}'
    for param in ['max_tokens', 'temperature']:
        if getattr(args, param) != DEFAULT_GEN_CONFIG[param]:
            file_path += f'_{param}-{getattr(args, param)}'
    file_path += f'.{file_type}'
    return file_path

def main():
    parser = argparse.ArgumentParser(
        description="Run sampling and evaluations using different samplers and evaluations."
    )
    parser.add_argument("--list-models", action="store_true", help="List available models")
    parser.add_argument("--model", type=str, help="Select a model by name", default="DeepSeek-R1-Distill-Qwen-1.5B")
    parser.add_argument("--debug", type=lambda x: (str(x).lower() == 'true'), help="Run in debug mode", default=False)
    parser.add_argument("--examples", type=int, help="Number of examples to use (overrides default)")
    parser.add_argument("--api_model", type=bool, help="The sampler is an API model or not", default=False)
    parser.add_argument("--eval_mode", type=str, help="Select the benchmark by name", default="gpqa")
    parser.add_argument("--temperature", type=float, default=DEFAULT_GEN_CONFIG['temperature'])
    parser.add_argument("--max_tokens", type=int, default=DEFAULT_GEN_CONFIG['max_tokens'])
    parser.add_argument("--random_seed", type=int, default=0)
    parser.add_argument("--ngpu", type=int, help="Number of GPUs to use", default=1)
    parser.add_argument("--auto-merge-lora", action="store_true", help="Auto-merge LoRA adapters to merged_model_path")
    parser.add_argument("--progress-interval", type=int, default=0, help="Seconds between heartbeat prints during evaluation (0 to disable).")
    parser.add_argument("--api-url", type=str, default="https://api.deepseek.com/v1/chat/completions", help="DeepSeek API base URL.")
    parser.add_argument(
        "--think-mode",
        type=str,
        default="nothinking",
        choices=["nothinking", "thinking", "morethinking"],
        help="Control thinking mode for local generation (API sampler ignores this by default).",
    )
    parser.add_argument("--force", action="store_true", help="Force rerun even if outputs already exist.")
    args = parser.parse_args()
    
    if args.list_models:
        print("Available models:")
        for model_name in MODEL_CONFIG.keys():
            print(f" - {model_name}")
        return

    if args.model not in MODEL_CONFIG:
        print(f"Error: Model '{args.model}' not found.")
        return

    MODEL_LIST = build_model_list(args, MODEL_CONFIG, [args.model])
    models = {args.model: MODEL_LIST[args.model]}
    

    api_key = os.environ.get("API_KEY")
    if api_key:
        print("[API] Using DeepSeek key from env (API_KEY)")
    else:
        print("[API] No DeepSeek key found in API_KEY")
    grading_sampler = APIChatCompletionSampler(api_key=api_key, api_url=args.api_url)
    equality_checker = APIChatCompletionSampler(api_key=api_key, api_url=args.api_url)
    
    def get_evals(eval_name, debug_mode):
        num_examples = args.examples if args.examples is not None else (10 if debug_mode else None)
        match eval_name:
            case "math":
                from math_eval import MathEval
                return MathEval(
                    equality_checker=equality_checker,
                    num_examples=num_examples,
                    n_repeats=1 if debug_mode else 1,
                    random_seed=args.random_seed,
                    split="math_500_test"
                )
            case "gpqa":
                from gpqa_eval import GPQAEval
                return GPQAEval(
                    n_repeats=1 if debug_mode else 1, 
                    num_examples=num_examples,
                    random_seed=args.random_seed
                )
            case "humaneval":
                from humaneval_eval import HumanEval
                return HumanEval(num_examples=10 if debug_mode else num_examples, random_seed=args.random_seed)
            case _:
                raise Exception(f"Unrecognized eval type: {eval_name}")

    evals = {args.eval_mode: get_evals(args.eval_mode, args.debug)}
    print(evals)
    debug_suffix = "_DEBUG" if args.debug else ""
    print(debug_suffix)
    mergekey2resultpath = {}

    for model_name, sampler in models.items():
        for eval_name, eval_obj in evals.items():
            file_stem = f'{eval_name}_{model_name.split("/")[-1]}'
            gen_filename = file_path_gen(args, eval_name, model_name, debug_suffix+"_Gen", "json")
            report_filename = file_path_gen(args, eval_name, model_name, debug_suffix, "html")
            result_filename = file_path_gen(args, eval_name, model_name, debug_suffix, "json")
            if not args.force and os.path.exists(gen_filename) and os.path.exists(report_filename) and os.path.exists(result_filename):
                print(f"[Skip] {eval_name} on {model_name}: outputs already exist.")
                mergekey2resultpath[f"{file_stem}"] = result_filename
                continue
            total_examples = getattr(eval_obj, "examples", None)
            total_count = len(total_examples) if total_examples is not None else None
            if total_count is not None:
                print(f"[Start] {eval_name} on {model_name} with {total_count} samples")
            else:
                print(f"[Start] {eval_name} on {model_name}")

            start_time = time.time()
            stop_event = threading.Event()

            def _heartbeat():
                while not stop_event.wait(args.progress_interval):
                    elapsed = int(time.time() - start_time)
                    print(f"[Progress] {eval_name} on {model_name} running... elapsed={elapsed}s")

            hb_thread = None
            if args.progress_interval > 0:
                hb_thread = threading.Thread(target=_heartbeat, daemon=True)
                hb_thread.start()
            try:
                result = eval_obj(sampler, gen_filename)
            finally:
                stop_event.set()
                if hb_thread is not None:
                    hb_thread.join(timeout=1)
            elapsed = int(time.time() - start_time)
            print(f"[Done] {eval_name} on {model_name} finished in {elapsed}s")
            print(f"Writing report to {report_filename}")
            with open(report_filename, "w") as fh:
                fh.write(common.make_report(result))
            metrics = result.metrics | {"score": result.score}
            print(metrics)
            with open(result_filename, "w") as f:
                f.write(json.dumps(metrics, indent=2))
            print(f"Writing results to {result_filename}")
            mergekey2resultpath[f"{file_stem}"] = result_filename

    merge_metrics = []
    for eval_model_name, result_filename in mergekey2resultpath.items():
        try:
            result = json.load(open(result_filename, "r+"))
        except Exception as e:
            print(e, result_filename)
            continue
        result_val = result.get("f1_score", result.get("score", None))
        eval_name = eval_model_name[: eval_model_name.find("_")]
        model_name = eval_model_name[eval_model_name.find("_") + 1 :]
        merge_metrics.append({"eval_name": eval_name, "model_name": model_name, "metric": result_val})
    merge_metrics_df = pd.DataFrame(merge_metrics).pivot(index=["model_name"], columns="eval_name")
        
    print("\nAll results: ")
    print(merge_metrics_df.to_markdown())
    return merge_metrics

if __name__ == "__main__":
    main()
