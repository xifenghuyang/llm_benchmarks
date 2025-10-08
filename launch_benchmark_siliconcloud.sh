#!/bin/bash
MODEL=${BENCHMARK_MODEL:-"meta-llama/llama3-8b"}
TOKENIZER=${BENCHMARK_TOKENIZER:-"meta-llama/llama3-8b"}
DATA=${BENCHMARK_DATA_PATH:-"$PWD/models/ShareGPT_Vicuna_unfiltered/ShareGPT_V3_unfiltered_cleaned_split.json"}
API_KEY=${BENCHMARK_API_KEY:-"XXX"}
NUM_WARMUP_REQUESTS=${BENCHMARK_NUM_WARMUP_REQUESTS:-256}
NUM_BENCHMARK_REQUESTS=${BENCHMARK_NUM_BENCHMARK_REQUESTS:-1024}
MAX_CONCURRENT_REQUESTS=${BENCHMARK_MAX_CONCURRENT_REQUESTS:-32}
RAMPUP_PERIOD=${BENCHMARK_RAMPUP_PERIOD:-60}
ENDPOINT=${BENCHMARK_ENDPOINT:-"v1/chat/completions"}
FIXED_PROMPT_LEN=${BENCHMARK_FIXED_PROMPT_LEN:-1024}
FIXED_OUTPUT_LEN=${BENCHMARK_FIXED_OUTPUT_LEN:-1024}
STOP_TOKEN_IDS=${BENCHMARK_STOP_TOKEN_IDS:-"90001"}
SEED=$((BENCHMARK_SEED + MAX_CONCURRENT_REQUESTS))
echo ${SEED}

ulimit -SHn 65535
ulimit -SHl unlimited

python3 benchmark_serving.py \
        --seed $SEED \
        --backend siliconcloud \
        --model $MODEL \
        --tokenizer $TOKENIZER \
        --dataset $DATA \
        --host 127.0.0.1 \
        --port 8000 \
        --api-key $API_KEY \
        --endpoint $ENDPOINT \
        --stop_token_ids $STOP_TOKEN_IDS \
        --stream \
        --num-warmup-requests $NUM_WARMUP_REQUESTS \
        --num-benchmark-requests $NUM_BENCHMARK_REQUESTS \
        --max-concurrent-requests $MAX_CONCURRENT_REQUESTS \
        --ramp-up-period $RAMPUP_PERIOD \
        --sampling-policy fixed \
        --fixed_prompt_len $FIXED_PROMPT_LEN \
        --fixed_output_len $FIXED_OUTPUT_LEN \
        --pad-requests \
        --generated-log-file "generated_${FIXED_PROMPT_LEN}_${FIXED_OUTPUT_LEN}.log" \
        --log-file "performance_${FIXED_PROMPT_LEN}_${FIXED_OUTPUT_LEN}.log"
