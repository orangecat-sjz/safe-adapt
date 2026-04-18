# SafeAdapt

This repository hosts the codebase for **SafeAdapt: Safety Alignment with Adaptive Thinking Allocation for Large Reasoning Models**. All generation outputs and evaluations live under `benchmark/`, extra jailbreak datasets are produced in `jail_attack/`, and the method implementation is in `Train/`. Please follow each subfolder README for the full workflow and usage details.

This workspace contains three main components:

- benchmark: reasoning and safety benchmarks.
- Train: GRPO training utilities, generation, and safety evaluation.
- jail_attack: jailbreak dataset generation utilities.

Environment setup

```
conda create -n safeadapt python=3.11
conda activate safeadapt
pip install -r requirements.txt
```

Quick start

- Edit model paths in `benchmark/config.py` and `Train/config.py` (placeholders are set to "Your model path").
- Set `API_KEY` in your environment for API-based safety evaluation.
- Follow the README in each subfolder for task-specific usage.
