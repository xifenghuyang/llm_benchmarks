# 性能验证

建议不要在部署了推理服务的机器上进行性能和精度验证，可能存在干扰，影响推理效率。

## 1、安装依赖:
pip3 install -r requirements.txt -i https://mirrors.tuna.tsinghua.edu.cn/pypi/web/simple

## 2、修改参数
```
# ！！！重要：修改BENCHMARK_TOKENIZER 为对应模型的参数路径，需包含tokenizer_config.json和tokenizer.json
BENCHMARK_TOKENIZER=/PATH/TO/qwen3-235b-tokenizer 

# 修改BENCHMARK_FIXED_PROMPT_LEN为对应模型的最大输入长度
export BENCHMARK_FIXED_PROMPT_LEN=2048
# 修改BENCHMARK_FIXED_OUTPUT_LEN为对应模型的最大输出长度
export BENCHMARK_FIXED_OUTPUT_LEN=1024
# 修改BENCHMARK_STOP_TOKEN_IDS为对应模型的stop token id，qwen系列模型为“151645 151643”
export BENCHMARK_STOP_TOKEN_IDS="1"

# 修改max_concurrent_requests_list为对应模型的最大并发请求数
export max_concurrent_requests_list=(1 2 4 8 16 32 64 128)
# 修改rampup_period_list为对应模型的 rampup间隔时间
export rampup_period_list=(50 50 50 50 70 80 100 145)
```


## 3、性能验证

### 3.1 test_deepseek_r1
```
# download ShareGPT dataset
bash download_sharegpt_dataset.sh
# set the model path and run benchmark
bash test_deepseek_r1.sh
如果不能访问huggingface。
可以指定 HF_ENDPOINT=https://hf-mirror.com bash test_deepseek_r1.sh
```

### 3.2 test_qwen

```
# download ShareGPT dataset
bash download_sharegpt_dataset.sh
# set the model path and run benchmark
bash test_qwen3_235b.sh
如果不能访问huggingface。
可以指定 HF_ENDPOINT=https://hf-mirror.com bash test_qwen3_235b.sh
```