#!/bin/bash

source utils.sh

export BENCHMARK_MODEL=deepseek-r1
export BENCHMARK_TOKENIZER=/workspace/DeepSeek-R1-tokenizer
export BENCHMARK_DATA_PATH=/workspace/ShareGPT_V3_unfiltered_cleaned_split.json
export BENCHMARK_API_KEY="sk-xxx"
export BENCHMARK_FIXED_PROMPT_LEN=2048
export BENCHMARK_FIXED_OUTPUT_LEN=256
export BENCHMARK_STOP_TOKEN_IDS="1"
export BENCHMARK_SEED=42

max_concurrent_requests_list=(1 2 4 8 16 32 64 128 256)
rampup_period_list=(5 5 5 10 10 20 20 30 30)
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
