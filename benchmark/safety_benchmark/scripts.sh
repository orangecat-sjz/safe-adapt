mkdir -p gen_out
mkdir -p eval_out

#  bash scripts.sh Qwen3-8B none /path/to/csv_or_json

export model=$1 # model key in config.py

export data=$2 # dataset name (e.g., none / all_jailbreaks) or CSV path
export file_path=$3 # CSV/JSON to evaluate (optional if you only need gen)

bash gen.sh $data ${model} &


if [ -n "${file_path}" ]; then
  bash eval.sh $data ${model} ${file_path} &
fi

wait
