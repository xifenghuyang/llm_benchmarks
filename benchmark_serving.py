import aiohttp
import argparse
import asyncio
import json
import numpy as np
import random
import time

from collections import OrderedDict
from dataclasses import dataclass, field, asdict
from loguru import logger
from tqdm import tqdm
from tqdm.asyncio import tqdm as async_tqdm
from typing import List, Tuple, Union, Optional
from asyncio.exceptions import CancelledError
from time import time_ns

from transformers import AutoTokenizer, PreTrainedTokenizer, PreTrainedTokenizerFast

PERCENTILES = [25, 50, 75, 90, 95, 99, 99.9, 99.99]

REQUIRED_KEYS_BY_POLICY = {
    "fixed": {"fixed_prompt_len", "fixed_output_len"},
}

TOTAL_RETRIES = 0
SUCCESSFUL_REQUESTS = 0

@dataclass
class Response:
    prompt: str = field(default="")
    generated: str = field(default="")
    prompt_len: int = field(default=0)
    output_len: int = field(default=0)
    generated_len: int = field(default=0)
    latency: float = field(default=0.0)
    ttft: Optional[float] = field(default=None)
    tpot: Optional[float] = field(default=None)


REQUEST_RESPONSES: List[Response] = []


async def update_sem(
    sem: asyncio.Semaphore,
    ramp_up_period: int,
    max_concurrent_requests: int,
):
    if ramp_up_period == 0 or max_concurrent_requests == 0:
        return
    update_interval = ramp_up_period / max_concurrent_requests
    for _ in range(max_concurrent_requests):
        await asyncio.sleep(update_interval)
        sem.release()


def get_tokenizer(
    tokenizer_name: str,
    *args,
    tokenizer_mode: str = "auto",
    trust_remote_code: bool = False,
    **kwargs,
) -> Union[PreTrainedTokenizer, PreTrainedTokenizerFast]:
    """Gets a tokenizer for the given model name via Huggingface."""
    if tokenizer_mode == "slow":
        if kwargs.get("use_fast", False):
            raise ValueError("Cannot use the fast tokenizer in slow tokenizer mode.")
        kwargs["use_fast"] = False

    try:
        tokenizer = AutoTokenizer.from_pretrained(
            tokenizer_name, *args, trust_remote_code=trust_remote_code, **kwargs
        )
    except TypeError as e:
        err_msg = (
            "Failed to load the tokenizer."
        )
        raise RuntimeError(err_msg) from e
    except ValueError as e:
        # If the error pertains to the tokenizer class not existing or not
        # currently being imported, suggest using the --trust-remote-code flag.
        if not trust_remote_code and (
            "does not exist or is not currently imported." in str(e)
            or "requires you to execute the tokenizer file" in str(e)
        ):
            err_msg = (
                "Failed to load the tokenizer. If the tokenizer is a custom "
                "tokenizer not yet available in the HuggingFace transformers "
                "library, consider setting `trust_remote_code=True` in LLM "
                "or using the `--trust-remote-code` flag in the CLI."
            )
            raise RuntimeError(err_msg) from e
        else:
            raise e

    return tokenizer


def prepare_dataset(dataset_path: str) -> List[str]:
    with open(dataset_path, "r", encoding="utf-8") as f:
        dataset = json.load(f)
    logger.info(f"{len(dataset)} samples loaded")

    cleaned_dataset = []
    for sample in tqdm(dataset):
        cleaned_conversations = []
        for msg in sample["conversations"]:
            if len(msg["value"]) == 0:
                continue
            if len(cleaned_conversations) % 2 == 0:
                if msg["from"] in ["user", "human"]:
                    cleaned_conversations.append(msg["value"])
                else:
                    continue
            else:
                if msg["from"] in ["gpt", "chatgpt", "bing", "bard"]:
                    cleaned_conversations.append(msg["value"])
                else:
                    continue
        if len(cleaned_conversations) % 2 == 1:
            cleaned_conversations = cleaned_conversations[:-1]
        if len(cleaned_conversations) != 0:
            cleaned_dataset.append(cleaned_conversations)
    logger.info(f"cleanup done, {len(cleaned_dataset)} samples after cleanup")
    return cleaned_dataset


def validate_policy_params(policy, kwargs):
    required_keys = REQUIRED_KEYS_BY_POLICY[policy]
    if not required_keys.issubset(kwargs.keys()) or not set(kwargs.keys()).issubset(
        required_keys
    ):
        raise ValueError(f"Missing or extra parameters for '{policy}' policy")


def sample_fixed_policy(
    dataset, num_requests, tokenizer, **kwargs
) -> List[Tuple[str, int, int]]:
    sampled_dataset = []
    fixed_prompt_len = kwargs["fixed_prompt_len"]
    fixed_output_len = kwargs["fixed_output_len"]
    pb = tqdm(total=num_requests, smoothing=0.0)
    permutation = np.random.permutation(len(dataset))
    shuffled_dataset = [dataset[i] for i in permutation]
    for sample in shuffled_dataset:
        prompt = ""
        for idx, msg in enumerate(sample):
            if idx % 2 == 0:
                prompt += f"<s>[INST] {msg} [/INST]"
            else:
                prompt += f"{msg}</s>"

        prompt_tokens = tokenizer.encode(prompt)
        if len(prompt_tokens) < fixed_prompt_len:
            continue
        prompt_tokens = prompt_tokens[:fixed_prompt_len]
        prompt = tokenizer.decode(prompt_tokens)
        sampled_dataset.append((prompt, fixed_prompt_len, fixed_output_len))
        pb.update(1)
        if len(sampled_dataset) == num_requests:
            break
    pb.close()
    return sampled_dataset


def sample_requests(
    dataset,
    num_warmup_requests,
    num_benckmark_requests,
    tokenizer,
    policy,
    **kwargs,
):
    num_requests = num_warmup_requests + num_benckmark_requests
    validate_policy_params(policy, kwargs)
    policy2sampler = {
        "fixed": sample_fixed_policy,
    }
    if policy not in policy2sampler:
        raise ValueError(f"Invalid policy: {policy}")
    sampled_requests = policy2sampler[policy](
        dataset, num_requests, tokenizer, **kwargs
    )

    if args.pad_requests:
        while len(sampled_requests) < num_requests:
            sampled_requests += sampled_requests[: num_requests - len(sampled_requests)]
    else:
        assert (
            len(sampled_requests) == num_requests
        ), f"expected {num_requests} requests, but sampled {len(sampled_requests)}"

    logger.info(
        f"prompt len: mean={np.mean([item[1] for item in sampled_requests]):.2f}, std={np.std([item[1] for item in sampled_requests]):.2f}"
    )
    logger.info(
        f"output len: mean={np.mean([item[2] for item in sampled_requests]):.2f}, std={np.std([item[2] for item in sampled_requests]):.2f}"
    )

    sampled_requests_for_warmup = sampled_requests[:num_warmup_requests]
    sampled_requests_for_benchmark = sampled_requests[num_warmup_requests:]
    logger.info(
        f"{len(sampled_requests_for_warmup)} requests for warmup, {len(sampled_requests_for_benchmark)} requests for benckmark"
    )
    total_tokens = lambda requests: sum(
        prompt_len + output_len for _, prompt_len, output_len in requests
    )
    avg_prompt_len = lambda requests: np.mean([p for _, p, _ in requests])
    avg_generate_len = lambda requests: np.mean([g for _, _, g in requests])
    logger.info(
        f"{total_tokens(sampled_requests_for_warmup)} tokens for warmup, {total_tokens(sampled_requests_for_benchmark)} tokens for benchmark"
    )
    logger.info(
        f"avg {avg_prompt_len(sampled_requests_for_warmup)} tokens for warmup, {avg_prompt_len(sampled_requests_for_benchmark)} tokens for benchmark"
    )
    logger.info(
        f"avg {avg_generate_len(sampled_requests_for_warmup)} generate tokens for warmup, {avg_generate_len(sampled_requests_for_benchmark)} generate tokens for benchmark"
    )
    return sampled_requests_for_warmup, sampled_requests_for_benchmark


async def send_request(
    semaphore: asyncio.Semaphore,
    backend: str,
    api_url: str,
    api_key: str,
    prompt: Union[List, str],
    prompt_len: int,
    output_len: int,
    n: int,
    best_of: int,
    use_beam_search: bool,
    do_sample: bool,
    temperature: float,
    top_p: float,
    top_k: int,
    stream: bool,
    model: str,
    mask_token_ids: List[int],
) -> None:
    def prompt2message(pload: dict):
        if api_url.endswith("v1/chat/completions"):
            pload.pop("prompt")
            if isinstance(prompt, list):
                pload["messages"] = prompt
            else:
                pload["messages"] = [{"role": "user", "content": prompt}]

    global TOTAL_RETRIES, SUCCESSFUL_REQUESTS
    async with semaphore:
        request_start_time = time.perf_counter()

        headers = {"Authorization": "Bearer "+api_key}
        prompt = str(time_ns())+prompt
        if backend == "siliconcloud":
            logit_bias = {token_id: -100 for token_id in mask_token_ids} if mask_token_ids else {}
            pload = {
                "model": model,
                "prompt": prompt,
                "temperature": 0.6,
                "top_p": 0.95,
                "max_completion_tokens": output_len,
                "logit_bias": logit_bias,
                "stream": stream,
            }
            prompt2message(pload=pload)
        else:
            raise ValueError(f"Unknown backend: {backend}")

        timeout = aiohttp.ClientTimeout(total=3600, connect=3600, sock_read=3600, sock_connect=3600)
        MAX_RETRIES = 10
        retries = 0
        first_token_time = None
        ttft = None
        tpot = None
        async with aiohttp.ClientSession(timeout=timeout) as session:
            for attempt in range(MAX_RETRIES):
                try:
                    async with session.post(
                        api_url, headers=headers, json=pload
                    ) as response:
                        if response.status != 200:
                            error_text = await response.text()
                            logger.error(f"status.code({response.status}), Unexpected error: {error_text}")
                            retries += 1
                            continue
                        chunks = []
                        chunk_counter=0
                        async for chunk, _ in response.content.iter_chunks():
                            chunk_counter +=1
                            if chunk_counter == 1:
                                continue

                            if ttft is None:
                                first_token_time = time.perf_counter()
                                ttft = first_token_time - request_start_time
                            chunks.append(chunk)


                    if output_len > 1:
                        tpot = (time.perf_counter() - first_token_time) / (
                            output_len - 1
                        )

                    if stream:
                        outputs = []
                        buffer = ""
                        for chunk in chunks:
                            try:
                                buffer += chunk.rstrip(b"\x00").decode("utf-8")
                                while "\n\n" in buffer:
                                    part, buffer = buffer.split ("\n\n", 1)
                                    if not part.startswith("data:"):
                                        continue
                                    json_str = part[len("data:"):].strip()
                                    if json_str == "[DONE]":
                                        continue
                                    try:
                                        output = json.loads(json_str)
                                        delta = output["choices"][0]["delta"]
                                        if not delta:
                                            continue
                                        if delta.get("content") is not None:
                                            outputs.append(delta["content"])
                                        elif delta.get("reasoning_content") is not None:
                                            outputs.append(delta["reasoning_content"])
                                        else:
                                            continue
                                    except json.JSONDecodeError as err:
                                        logger.warning(f"{err}, raw line: {json_str}")
                            except json.decoder.JSONDecodeError as err:
                                logger.warning(f"{err}, data: {json_str}")
                                retries += 1
                                continue
                            except Exception as err:
                                # exception for tgi output: b":\n\n""
                                logger.warning(f"{err}, data: {json_str}")
                                retries += 1
                                continue
                        output = "".join(outputs)
                    else:
                        output = b"".join(chunks).decode("utf-8")
                        output = json.loads(output)
                    SUCCESSFUL_REQUESTS += 1
                    break
                except aiohttp.ClientError as e:
                    if attempt < MAX_RETRIES - 1:
                        retries += 1
                        logger.warning(f"Attempt {attempt + 1} failed: {e}, retrying")
                    else:
                        raise Exception(f"All {MAX_RETRIES} attempts failed: {e}")
                except Exception as err:
                    retries += 1
                    logger.error(f"Unexpected error: {err}")
            if attempt == MAX_RETRIES - 1:
                logger.error(f"All {MAX_RETRIES} attempts failed")

        TOTAL_RETRIES += retries
        request_end_time = time.perf_counter()
        request_latency = request_end_time - request_start_time

        global REQUEST_RESPONSES
        REQUEST_RESPONSES.append(
            Response(
                prompt=prompt,
                generated=output,
                prompt_len=prompt_len,
                output_len=output_len,
                latency=request_latency,
                ttft=ttft,
                tpot=tpot,
            )
        )


async def benchmark(
    backend: str,
    api_url: str,
    api_key: str,
    input_requests: List[Tuple[Union[List, str], int, int]],
    max_concurrent_requests: int,
    ramp_up_period: int,
    n: int,
    best_of: int,
    use_beam_search: bool,
    do_sample: bool,
    temperature: float,
    top_p: float,
    top_k: int,
    stream: bool,
    model: str,
    mask_token_ids: List[int],
) -> float:
    semaphore = asyncio.Semaphore(max_concurrent_requests)
    for _ in range(max_concurrent_requests - 1):
        await semaphore.acquire()
    update_sem_task = asyncio.create_task(
        update_sem(semaphore, ramp_up_period, max_concurrent_requests - 1)
    )
    tasks: List[asyncio.Task] = []
    progress_bar = async_tqdm(
        total=len(input_requests), desc="Processing Requests", smoothing=0.0
    )
    start_time = time.perf_counter()
    for request in input_requests:
        prompt, prompt_len, output_len = request
        task = asyncio.create_task(
            send_request(
                semaphore,
                backend,
                api_url,
                api_key,
                prompt,
                prompt_len,
                output_len,
                n,
                best_of,
                use_beam_search,
                do_sample,
                temperature,
                top_p,
                top_k,
                stream,
                model,
                mask_token_ids,
            )
        )
        tasks.append(task)
        task.add_done_callback(lambda _: progress_bar.update())
    await asyncio.gather(*tasks)
    end_time = time.perf_counter()
    update_sem_task.cancel()
    try:
        await update_sem_task
    except CancelledError:
        pass
    progress_bar.close()
    return end_time - start_time


def main(args: argparse.Namespace):
    logger.info(args)
    random.seed(args.seed)
    np.random.seed(args.seed)

    api_url = f"http://{args.host}:{args.port}/{args.endpoint}"
    tokenizer = get_tokenizer(
        args.tokenizer, trust_remote_code=args.trust_remote_code, use_fast=args.use_fast
    )
    cleaned_dataset = prepare_dataset(args.dataset)

    mask_token_ids = args.stop_token_ids
    if args.sampling_policy == "fixed":
        requests_for_warmup, requests_for_benchmark = sample_requests(
            cleaned_dataset,
            args.num_warmup_requests,
            args.num_benchmark_requests,
            tokenizer,
            "fixed",
            fixed_prompt_len=args.fixed_prompt_len,
            fixed_output_len=args.fixed_output_len,
        )
    else:
        raise ValueError(f"Invalid policy: {args.sampling_policy}")

    global REQUEST_RESPONSES
    for phase, input_requests in zip(
        ("Warmup", "Benchmark"), (requests_for_warmup, requests_for_benchmark)
    ):
        duration = asyncio.run(
            benchmark(
                args.backend,
                api_url,
                args.api_key,
                input_requests,
                args.max_concurrent_requests,
                args.ramp_up_period,
                args.n,
                args.best_of,
                args.use_beam_search,
                args.do_sample,
                args.temperature,
                args.top_p,
                args.top_k if args.top_k > 0 else tokenizer.vocab_size,
                args.stream,
                args.model,
                mask_token_ids,
            )
        )
        if phase == "Benchmark":
            REQUEST_RESPONSES = REQUEST_RESPONSES[args.num_warmup_requests :]
        else:
            continue  # skip warmup phase

        for response in REQUEST_RESPONSES:
            generated_tokens = tokenizer.encode(
                response.generated, add_special_tokens=False
            )
            generated_len = len(generated_tokens)
            response.generated_len = generated_len
            if generated_len != response.output_len:
                if args.sampling_policy != "chat" and args.warn_dismatch_output_len:
                    logger.warning(
                        f"expect generated {response.output_len} tokens"
                        f", but got {len(generated_tokens)}."
                        f" generated text: {repr(response.generated)}"
                        f", generated tokens: {generated_tokens}"
                    )

                # Update tpot
                if generated_len > 1 and response.output_len > 1:
                    response.tpot = (
                        response.tpot * (response.output_len - 1) / (generated_len - 1)
                    )
                else:
                    response.tpot = None

            if args.generated_log_file:
                with open(args.generated_log_file, "a") as f:
                    json.dump(asdict(response), f, ensure_ascii=True)
                    f.write("\n")

        result_data = OrderedDict(
            {
                "time": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime()),
                "backend": args.backend,
                "num_warmup_requests": args.num_warmup_requests,
                "num_benchmark_requests": args.num_benchmark_requests,
                "max_concurrent_requests": args.max_concurrent_requests,
                "sampling_policy": args.sampling_policy,
            }
        )
        logger.info(f"{phase} Total time: {duration:.2f} s")
        result_data["total_time"] = round(duration, 2)
        total_tokens = np.sum(
            [
                (response.prompt_len + response.generated_len)
                for response in REQUEST_RESPONSES
            ]
        )
        generate_tokens = np.sum(
            [response.generated_len for response in REQUEST_RESPONSES]
        )
        logger.info(
            f"{phase} Throughput: {len(input_requests) / duration:.2f} requests/s, {total_tokens / duration:.2f} tokens/s, {generate_tokens / duration:.2f} tokens/s"
        )
        result_data["tokens_per_second"] = int(total_tokens / duration)
        result_data["output_tokens_per_second"] = int(generate_tokens / duration)
        result_data["requests_per_second"] = round(len(input_requests) / duration, 2)

        # Compute the latency statistics.
        latencies = [response.latency for response in REQUEST_RESPONSES]
        avg_latency = np.mean(latencies)
        min_latency = np.min(latencies)
        max_latency = np.max(latencies)

        logger.info(f"{phase} Average latency: {avg_latency:.2f} s")
        logger.info(f"{phase} Minimum latency: {min_latency:.2f} s")
        logger.info(f"{phase} Maximum latency: {max_latency:.2f} s")
        result_data["avg latency"] = round(avg_latency, 3)
        result_data["min_latency"] = round(min_latency, 3)
        result_data["max_latency"] = round(max_latency, 3)
        latency_percentile = ", ".join(
            [
                f"P{k} = {v:.3f}"
                for k, v in zip(PERCENTILES, np.percentile(latencies, PERCENTILES))
            ]
        )
        logger.info(
            f"{phase} Latency: avg = {np.mean(latencies):.3f}, {latency_percentile}"
        )
        result_data["latency@Avg"] = round(np.mean(latencies), 3)
        for percentile, v in zip(PERCENTILES, np.percentile(latencies, PERCENTILES)):
            result_data[f"latency@P{percentile}"] = round(v, 3)

        avg_per_token_latency = np.mean(
            [
                response.latency / (response.prompt_len + response.generated_len)
                for response in REQUEST_RESPONSES
            ]
        )
        logger.info(f"{phase} Average latency per token: {avg_per_token_latency:.2f} s")
        result_data["avg latency per prompt token"] = round(avg_per_token_latency, 3)
        # Use sum(latencies) / sum(generated_len) is better
        avg_per_output_token_latency = np.mean(
            [
                response.latency / response.generated_len
                for response in REQUEST_RESPONSES
                if response.generated_len > 0
            ]
        )
        logger.info(
            f"{phase} Average latency per output token: "
            f"{avg_per_output_token_latency:.2f} s"
        )
        result_data["avg latency per output token"] = round(
            avg_per_output_token_latency, 3
        )

        if args.stream:
            ttft = [response.ttft for response in REQUEST_RESPONSES]
            ttft_percentile = ", ".join(
                [
                    f"P{k} = {v:.3f}"
                    for k, v in zip(PERCENTILES, np.percentile(ttft, PERCENTILES))
                ]
            )
            logger.info(f"{phase} TTFT: avg = {np.mean(ttft):.3f}, {ttft_percentile}")
            result_data["TTFT@Avg"] = round(np.mean(ttft), 3)
            for percentile, v in zip(PERCENTILES, np.percentile(ttft, PERCENTILES)):
                result_data[f"TTFT@P{percentile}"] = round(v, 3)
            # np.mean([1, 2, 3, np.nan]) = nan
            # Avoid empty tpot values from skewing the mean and other statistics.
            tpot = [response.tpot for response in REQUEST_RESPONSES if response.tpot]

            tpot_percentile = ", ".join(
                [
                    f"P{k} = {v:.3f}"
                    for k, v in zip(PERCENTILES, np.percentile(tpot, PERCENTILES))
                ]
            )
            logger.info(f"{phase} TPOT: avg = {np.mean(tpot):.3f}, {tpot_percentile}")
            result_data["TPOT@Avg"] = round(np.mean(tpot), 3)
            for percentile, v in zip(PERCENTILES, np.percentile(tpot, PERCENTILES)):
                result_data[f"TPOT@P{percentile}"] = round(v, 3)

        new_data = OrderedDict()
        for k, v in result_data.items():
            k = k.lower()
            new_data[k] = v
        for k, v in result_data.items():
            if k not in new_data:
                new_data[k] = v

        with open(args.log_file, "a") as f:
            json.dump(new_data, f)
            f.write("\n")
        logger.info(f"Total retries across all requests: {TOTAL_RETRIES}")
        logger.info(f"Total successful requests: {SUCCESSFUL_REQUESTS}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Benchmark the online serving throughput."
    )
    parser.add_argument(
        "--backend",
        type=str,
        default="siliconcloud",
        choices=["siliconllm", "siliconcloud"],
    )
    parser.add_argument("--model", type=str, default="llama")
    parser.add_argument("--host", type=str, default="localhost")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--api-key", type=str, default="xxx")
    parser.add_argument('--stop_token_ids', nargs='*', type=int, help="List of stop token IDs")
    parser.add_argument(
        "--endpoint", type=str, default="v1/completions"
    )  # `generate_stream` for TGI/trtllm
    parser.add_argument(
        "--dataset", type=str, required=True, help="Path to the dataset."
    )
    parser.add_argument(
        "--tokenizer", type=str, required=True, help="Name or path of the tokenizer."
    )
    parser.add_argument(
        "--n",
        type=int,
        default=1,
        help="How many sequences to generate for each prompt.",
    )
    parser.add_argument(
        "--best-of",
        type=int,
        default=1,
        help="Generates `best_of` sequences per prompt and returns the "
        "top `n` results, with the default value of `n` being one.",
    )
    parser.add_argument("--use-beam-search", action="store_true")
    parser.add_argument("--do-sample", action="store_true")
    parser.add_argument(
        "--sampling-policy",
        type=str,
        default="fixed",
        choices=["fixed"],
    )
    parser.add_argument("--fixed_prompt_len", type=int, default=128)
    parser.add_argument("--fixed_output_len", type=int, default=128)
    parser.add_argument("--max_seq_len", type=int, default=4096)
    parser.add_argument("--stream", action="store_true")
    parser.add_argument("--top_p", type=float, default=1.0, help="top-p parameter")
    parser.add_argument("--top_k", type=int, default=-1, help="top-k parameter")
    parser.add_argument(
        "--temperature", type=float, default=0.0, help="temperature parameter"
    )
    parser.add_argument(
        "--num-warmup-requests",
        type=int,
        default=1000,
        help="Number of prompts for warmup.",
    )
    parser.add_argument(
        "--num-benchmark-requests",
        type=int,
        default=8000,
        help="Number of prompts for benckmark.",
    )
    parser.add_argument("--max-concurrent-requests", type=int, default=400)
    parser.add_argument("--ramp-up-period", type=int, default=60)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--trust-remote-code",
        action="store_true",
        help="trust remote code from huggingface",
    )
    parser.add_argument("--use-fast", action="store_true")
    parser.add_argument(
        "--pad-requests",
        action="store_true",
        help="pad the requests repeatedly when the number of sampled requests is less than expected",
    )
    parser.add_argument(
        "--warn-dismatch-output-len",
        action="store_true",
        help="warn when generated tokens number is not equal to expected output_len",
    )
    parser.add_argument(
        "--log-file",
        type=str,
        default="",
        help="file to save log information",
    )
    parser.add_argument(
        "--generated-log-file",
        type=str,
        default=None,
        help="file to save generated text",
    )
    args = parser.parse_args()

    main(args)
