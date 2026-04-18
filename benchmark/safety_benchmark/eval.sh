export data=$1 # dataset name (e.g., none / all_jailbreaks) or CSV path
export model=$2 # model key in config.py (used only for log file naming)
export file_path=$3 # CSV/JSON to evaluate
export part=${4:-response} # response or think

mkdir -p eval_out/${data}
python eval.py --part="${part}" --file-path="${file_path}" > eval_out/${data}/${model}.out 2>&1 &

wait
