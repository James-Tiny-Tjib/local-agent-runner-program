# Reproducing the Q2_K tests

Run from the project root in the same WSL distribution with the existing Compose service idle. The script uses the local Ollama API and the existing model only. Each case unloads that model using keep_alive=0 to force Ollama to apply the new thread count. The final case stays in memory with a five-minute keep-alive. The script checks for other loaded models before each case. No Docker restart is involved.

```bash
python3 benchmarks/diagnostics/run.py 30:4 0:4 41:4 30:8 30:1 30:12 30:16
python3 benchmarks/diagnostics/run.py 30:15 30:8:128:3 41:16:128:2 0:8:8:1 0:16:8:1 30:8:16:2
python3 benchmarks/diagnostics/summarize.py
```

Each argument gives GPU layers, CPU threads, optional token cap and optional warm repeat count. Thread count zero omits num_thread. The defaults are 16 generated tokens and two warm repeats. Both batches use the binary search question in ../inference.py, chat, no thinking, no streaming, seed 42, temperature zero and context 4096. All cases are sequential. The 128-token cap reproduces the original request length. Compare equal caps to minimize short-run bias.

## Files and measurements

* summary.csv contains the output of summarize.py for the recorded runs. Cases are numbered from zero within each timestamped batch. Run zero is a new runner with an uncached prompt. OS file cache is left intact. Later runs reuse 19 of 20 prompt tokens. The API counts cached tokens in prompt_n.
* host.jsonl records model identity, image ID, version, CPU, GPU, selected environment settings and container limits. runs.jsonl holds request settings, API timings in ns, model residency and cgroup snapshots. The generated text is omitted. Each case-run.log is a cumulative selection from Docker logs since the case began. original.log preserves the earlier 30-layer run from the service logs.
* tok_s uses eval_count divided by eval_duration in seconds, as in ../inference.py. The llama-server text log uses one fewer interval for its rate. This difference matters most in the short tests. Load, prompt evaluation, decode and client wall time are reported separately.
* cores is container CPU seconds divided by wall seconds for the entire request. mem_MiB is cgroup memory.current including file cache at request end. anon_MiB is anonymous memory. Major faults and throttling are container deltas. Swap page counts are WSL-wide deltas. The second batch adds scheduler.jsonl with per-thread guest schedstat snapshots before and after each warm request, in CPU ns, runnable wait ns and timeslices.
* gpu.csv samples the whole device every 200 ms. Summary medians use valid numeric samples during the estimated decode window ending at client receipt. Missing or error samples are excluded. Some CPU-only readings were unreliable, including zero VRAM and driver errors. Use the backend logs for placement. GPU utilization can miss bursts and very short runs have few samples. Summarize in the original local time zone.
