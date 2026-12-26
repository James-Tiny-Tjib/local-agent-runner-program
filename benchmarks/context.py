import json
import sys
import time
import urllib.request

BASE_URL = "http://127.0.0.1:8080"
OUTPUT_TOKENS = 128


def post(endpoint, payload):
    request = urllib.request.Request(
        BASE_URL + endpoint,
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )

    with urllib.request.urlopen(request, timeout=7200) as response:
        return json.load(response)


def benchmark(target):
    # Generate synthetic repository-like content.
    text = "\n".join(
        f"Module {i}: Parse the input, validate its structure, "
        f"process the results, and return the output."
        for i in range(target)
    )

    tokens = post("/tokenize", {
        "content": text,
        "add_special": True,
    })["tokens"][:target]

    print(f"\nTesting {len(tokens):,} input tokens...", flush=True)

    start = time.perf_counter()

    response = post("/completion", {
        "prompt": tokens,
        "n_predict": OUTPUT_TOKENS,
        "temperature": 0,
        "ignore_eos": True,
        "cache_prompt": False,
        "stream": False,
    })

    elapsed = time.perf_counter() - start
    timings = response["timings"]

    print(f"Prompt tokens:     {timings['prompt_n']:,}")
    print(f"Generated tokens:  {timings['predicted_n']:,}")
    print(f"Prefill speed:     {timings['prompt_per_second']:.2f} tok/s")
    print(f"Generation speed:  {timings['predicted_per_second']:.2f} tok/s")
    print(f"Total wall time:   {elapsed:.2f}s")


if __name__ == "__main__":
    sizes = [int(arg) for arg in sys.argv[1:]]

    for size in sizes:
        benchmark(size)
