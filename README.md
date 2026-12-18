# Data Parallel Training & Gradient Aggregation Benchmark

A small benchmark comparing three ways of training the same model:

| Method | Workers | Idea |
|---|---|---|
| Single worker | 1 | Baseline: one replica sees all the data |
| Data parallel – central averaging | 2 | Each worker computes gradients on its shard; one place averages them all |
| Data parallel – tree aggregation | 2 | Gradients are combined pairwise in a tree (reduce-style) before the update |

> **Important:** workers are *logical replicas simulated sequentially on one GPU*. This is **not** multi-GPU or distributed execution, and communication bytes are an estimate, not measured network/PCIe traffic.

## Results (NVIDIA GeForce RTX 5060 Ti, CUDA)

| Method | Workers | Time (s) | Test accuracy | Speedup |
|---|---:|---:|---:|---:|
| Single worker | 1 | 0.764 | 100.00% | 1.00x |
| Data parallel – central averaging | 2 | 0.404 | 100.00% | 1.89x |
| Data parallel – tree aggregation | 2 | 0.387 | 100.00% | 1.97x |

Raw numbers: [`results/benchmark_results.csv`](results/benchmark_results.csv)

| Training time | Speedup | Accuracy |
|---|---|---|
| ![time](results/training_time.png) | ![speedup](results/speedup.png) | ![acc](results/accuracy.png) |

## Terminal output

Final run (RTX 5060 Ti, CUDA):

![Terminal results](docs/terminal_results.png)

Setup and run in `cmd`:

![Terminal setup](docs/terminal_setup.png)

## Takeaways

- All three methods reach the same test accuracy, so gradient aggregation did not hurt model quality.
- Both data-parallel variants finished faster than the baseline; tree aggregation was ~4% faster than central averaging (0.387 s vs 0.404 s).

## Caveats (read before citing the numbers)

- Single short run per method, with sub-second timings; timing noise and GPU warm-up can be a large share of the result. Repeat several runs and report mean ± std.
- Because replicas run sequentially on one device, a speedup above 1x cannot come from true parallel execution. Check what differs in the workload (per-worker batch size, shard size, warm-up, kernel launch overhead) before attributing it to parallelism.
- 100% test accuracy suggests the task is easy or saturated, so accuracy does not discriminate between methods here.
- An earlier run on the same machine (see `docs/`) gave very different numbers (≈18% / 1.8% accuracy and 0.43x / 0.58x "speedup"), so results are sensitive to configuration. Document the exact settings of the run you report.

## Run it

```bash
pip install -r requirements.txt
python benchmark.py
```

Outputs are written to `results/` (`benchmark_results.csv`, `training_time.png`, `accuracy.png`, `speedup.png`).

## Repo layout

```
benchmark.py        # the benchmark script (copy your file here)
requirements.txt
results/            # CSV + charts from the reported run
docs/               # terminal screenshots
slides/             # presentation (.pptx) + build_deck.py
```

## Next steps

- Real multi-GPU runs with `torch.distributed` (NCCL all-reduce), including ring all-reduce
- Measure communication volume instead of estimating it
- More workers (2, 4, 8) and larger models to study scaling efficiency
- Multiple seeds with confidence intervals
