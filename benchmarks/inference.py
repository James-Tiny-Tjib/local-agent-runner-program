import json
import time
import urllib.request
import statistics

URL = "http://127.0.0.1:11434/api/chat"

payload = {
    "model": "qwen3:14b-q4_K_M",
    "messages": [
        {
            "role": "user",
            "content": "Explain binary search in three sentences."
        }
    ],
    "stream": False,
    "keep_alive": "5m",
    "options": {
        "num_gpu" : 41,
        "num_thread" : 8,
        "temperature": 0,
        "seed": 42,
        "num_ctx": 4096,
        "num_predict": 128
    },
    "think": False,
}

def benchmark():
    request = urllib.request.Request(
        URL,
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
        method="POST"
    )

    start = time.perf_counter()

    with urllib.request.urlopen(request, timeout=180) as response:
        result = json.load(response)

    wall_time = time.perf_counter() - start
    generation_time = result["eval_duration"] / 1e9

    return {
        "wall_time": wall_time,
        "load_time": result["load_duration"] / 1e9,
        "prompt_tokens": result["prompt_eval_count"],
        "cached_tokens": result.get("prompt_eval_cached_count", 0),
        "output_tokens": result["eval_count"],
        "tokens_per_second": result["eval_count"] / generation_time
    }


results = []

for i in range(6):
    result = benchmark()
    results.append(result)

    label = "Cold" if i == 0 else f"Warm {i}"

    print(
        f"{label:7} | "
        f"Total: {result['wall_time']:6.2f}s | "
        f"Load: {result['load_time']:6.2f}s | "
        f"Speed: {result['tokens_per_second']:6.2f} tok/s | "
        f"Cached: {result['cached_tokens']}"
    )

warm_speeds = [
    r["tokens_per_second"]
    for r in results[1:]
]

print(f"\nWarm median: {statistics.median(warm_speeds):.2f} tok/s")
