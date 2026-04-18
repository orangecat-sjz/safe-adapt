export data=$1 # dataset name (e.g., none / all_jailbreaks) or CSV path
export model=$2 # model key in config.py

mkdir -p gen_out/${data}
python gen.py --data=${data} --model=${model} > gen_out/${data}/${model}.out 2>&1 &

wait
