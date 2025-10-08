#!/bin/bash

source utils.sh

export BENCHMARK_MODEL=qwen3/qwen3-235b
export BENCHMARK_TOKENIZER=/PATH/TO/qwen3-235b-tokenizer
export BENCHMARK_DATA_PATH=`pwd`/models/ShareGPT_Vicuna_unfiltered/ShareGPT_V3_unfiltered_cleaned_split.json
export BENCHMARK_API_KEY="sk-xxx"
export BENCHMARK_FIXED_PROMPT_LEN=2048
export BENCHMARK_FIXED_OUTPUT_LEN=1024
export BENCHMARK_STOP_TOKEN_IDS=“151645 151643”
export BENCHMARK_SEED=42

max_concurrent_requests_list=(1 2 4 8 16 32 64 128)
rampup_period_list=(50 50 50 50 70 80 100 145)
num_warmup_requests_ratio=4
num_benchmark_requests_ratio=16

for ((i=0; i<${#max_concurrent_requests_list[@]}; i++)); do
    max_concurrent_requests=${max_concurrent_requests_list[i]}
    rampup_period=${rampup_period_list[i]}
    export BENCHMARK_RAMPUP_PERIOD=$rampup_period
    export BENCHMARK_NUM_WARMUP_REQUESTS=$(max 16 $(expr $max_concurrent_requests \* $num_warmup_requests_ratio))
    export BENCHMARK_NUM_BENCHMARK_REQUESTS=$(max 16 $(expr $max_concurrent_requests \* $num_benchmark_requests_ratio))
    export BENCHMARK_MAX_CONCURRENT_REQUESTS=$max_concurrent_requests
    bash launch_benchmark_siliconcloud.sh
done
