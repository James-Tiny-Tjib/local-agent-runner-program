# Qwen3 14B Q2_K inference on this WSL2 laptop

**Set `options.num_thread` to 8 for hybrid inference.** At 30 GPU layers the warm median rose from 1.35 to 22.73 tok/s on the original question, a 16.8× gain. For this model at context 4096, use `num_gpu: 41` when VRAM is available. It reached 46.04 tok/s. These are per-request suggestions. The existing benchmark and Compose settings are unchanged.

## Evidence for the cause

The original [benchmark](../inference.py) leaves the thread count unset. The [original runner log](original.log) shows 16 generation and 16 batch threads. Its first 84 tokens took 91.32 seconds to generate, separate from 8.62 seconds loading and 0.97 seconds processing the prompt. The [five saved warm runs](../results/qwen14_2_30.txt) also ran slowly with negligible load time.

The controlled sweep below kept the prompt, context, 16-token output length and 30/41 GPU placement fixed. Rates are medians of two warm requests. CPU usage is the mean number of logical CPUs occupied by the container during a warm request.

| Threads | Load s, first | Prompt ms, first | Warm tok/s | CPU cores |
|---:|---:|---:|---:|---:|
| 1 | 3.49 | 1686 | 8.50 | 1.00 |
| 4 | 5.25 | 505 | 19.00 | 3.13 |
| 8 | 3.18 | 376 | 24.24 | 5.44 |
| 12 | 3.14 | 311 | 23.96 | 7.99 |
| 15 | 3.73 | 620 | 2.72 | 14.21 |
| 16 | 4.57 | 779 | 1.35 | 15.16 |

At four threads on the same short test, CPU-only reached 7.25 tok/s, hybrid 19.00 and full GPU 46.38. Eight threads matched twelve within about 1.2% while using fewer CPU resources. The exact optimum and the onset between 12 and 15 were not measured.

With the original 128-token cap, both configurations below generated 84 tokens. Each row separates the first load and uncached prompt from warm medians.

| GPU layers / threads | Load s | Prompt ms | Warm prompt ms | Warm decode s | Warm tok/s | Warm wall s |
|---|---:|---:|---:|---:|---:|---:|
| 30 / 8 | 3.12 | 363 | 45 | 3.70 | 22.73 | 3.76 |
| 41 / 16 | 3.13 | 98 | 21 | 1.82 | 46.04 | 1.86 |

## Environment and placement

WSL2 exposed an Intel Core Ultra 9 285H as one socket, 16 cores, one thread each, one NUMA node, CPUs 0–15 and 15,739 MiB RAM. Linux reported a uniform 3686.397 MHz with no cpu0 cpufreq interface. This cannot establish physical core assignment or boost behavior. Docker allowed all 16 CPUs with no CPU quota, memory limit or swap cap. No measured warm request hit CPU quota throttling.

Ollama 0.40.25 launched llama-server with one slot, context 4096, batch and microbatch 512, flash attention auto, Alder Lake CPU library with AVX2, AVX-VNNI, FMA, F16C and repacking. AVX-512 was absent from WSL flags. GPU cases loaded the CUDA v13 library with CUDA graph support. Compose allowed one loaded model and one parallel request.

| GPU layers | CPU model MiB | GPU model MiB | CPU / GPU KV MiB | Decode graph splits |
|---|---:|---:|---:|---:|
| [0](20261223-032840/1-0.log) | 5481.74 including repack | 0 | 640 / 0 | 1 |
| [30](20261223-032840/3-0.log) | 1516.60 | 3965.14 | 176 / 464 | 24 |
| [41](20261223-032840/2-0.log) | 243.43 | 5238.32 | 0 / 640 | 2 |

For 30 layers the log specifies 29 repeating layers plus output on GPU, leaving 11 repeating layers on CPU. At 41 the backend reports 41/41 and all KV on CUDA but separately prints 39 repeating layers plus output. The counts disagree by one. Full GPU here means the backend's 41/41 designation. Some CPU mapping remains.

## Why CPU thread count is decisive

The matched CPU-only control used an eight-token cap and one warm repeat per setting. The [8-thread log](20261223-033018/3-1.log) and [16-thread log](20261223-033018/4-1.log) both show only the CPU backend and one graph split. Warm generation fell from 11.39 to 0.386 tok/s. The first runs showed the same effect at 11.57 and 0.397. The slow warm request consumed 15.88 cores for 23.35 seconds. Across matching llama-server threads, guest schedstat increased by 370.75 CPU seconds and 2.93 runnable-wait seconds. Most thread time was charged as running. This does not measure Windows host preemption or distinguish useful computation from spinning. Returning to eight hybrid threads after this test recovered 23.44 and 23.68 tok/s at the 16-token cap.

At 16 hybrid threads the two warm requests had zero major faults, one WSL swap-in page each, zero swap-outs and about 6756 MiB of container memory including cache. CPU-only loads did cause some swapping, but even the slow CPU-only warm run saw just four swap-ins and no swap-outs. Sustained paging does not explain the collapse.

During the slow hybrid warm runs, median GPU utilization was 0% in both, with SM clocks of 240 and 277 MHz and 4698 MiB used. Brief activity can fall between samples. At eight hybrid threads over 84 tokens, warm medians were 34–36% and 1785–1927 MHz at the same VRAM use. Full offload reached 95%, 2430–2520 MHz and 6112 MiB. This is consistent with the GPU waiting for CPU work. Low clocks alone do not demonstrate throttling.

**Confirmed** — The default 16-worker CPU path caused the severe regression here. CUDA synchronization is unnecessary to reproduce it. The unchanged 24 decode graph splits at eight and sixteen hybrid threads also cannot by themselves explain the gap.

**Still uncertain** — Worker barriers or spinning amplified by unequal core speeds or WSL scheduling could waste CPU time near saturation. Proving the mechanism would require profiling worker stacks or comparing host scheduling traces. Hybrid graph transfers may add overhead, but graph splits are not a count of transfers. There was no native Linux comparison or CUDA trace. Only Q2_K was tested. Applying the same thread setting to Q4 is a hypothesis.

See [per-request data](summary.csv), [method and commands](METHOD.md), [runner](run.py) and [summary script](summarize.py). All 38 requests were checked against runner logs for thread count and backend placement and against the API for prompt cache counts.
