# Archived measurements

| File | Scope |
|---|---|
| `masked-mqar.json` | Drawers and PK-strong at 15,000 optimizer updates. Seed 0 at 256 cells/head and seeds 0–2 at 1,024 and 4,096. Includes the 256-cell SDM checkpoint with partial 14,500/15,000 training. |
| `manuscript-supplement.json` | Frozen score and config records for the pinned-runtime repeat, all sixteen continuation blocks, legacy normalized-factor control, initialization and optimization studies, Palindrome, and enwik8. |
| `frozen-diagnostics.json.gz` | Per-head routing and readout evidence from the saved seed-spread, addressing-gradient, self-copy and reverse-readout probes. The compressed file contains JSON. |
| `decode-components.json` | Apple M4 CPU and MPS component timings for 256–1,048,576 cells/head. Projection, PK factor scoring, selectors, and sparse state access have separate timings. Nine rounds per condition. |
| `decode-full-historical.json` | Separate Apple M4 CPU, FP32, 256-cell historical checkpoint-decoder benchmark. Includes batch 1 and 64, nine interleaved rounds per condition, and the reference checks. Drawers used its original PyTorch router. The optimized PK control used packed scoring and an exact compiled merge. |

Held-out Masked MQAR uses 16 sequences from each of seeds 915001 and 915002 per load. An item in `counts_by_seed` is the number of correct query-key predictions for a sequence. Divide the sum by the number of sequences times facts per sequence to recover recall. Sequence order is preserved for paired comparisons. Available `inputs_sha256` values fingerprint inputs and targets together, in evaluator seed order. The original 256-cell Drawers and PK score artifacts retain per-sequence counts at seven loads. They do not have the later per-load fingerprint fields. The partial SDM receipt retains its own fingerprints. Both older Drawers and PK launch logs identify M4.

The timing archives contain raw rounds so readers can recompute medians and dispersion. Component timing measures preallocated sparse access separately from the selector and projection. The full-model archive has different batching, threading, and implementation conditions. See the [provenance notes](../PROVENANCE.md) for what was exported.

### Reading the supplementary records

- The repeat uses the same training seed, original comparison-pair tensors, and the recorded first training batch and RNG state. Its runtime and output checkpoint are recorded separately. It counts as a same-seed repeat.
- The continuation section contains both routers, two schedules, and four blocks per schedule. Each block resets AdamW and a 500-step OneCycle schedule at peak LR 0.0001 (warmup fraction 0.25, divisor 10, final divisor 10, weight decay 0.1). Fixed blocks repeat identical generated batches. The paired intervals group by held-out sequence and do not estimate uncertainty across training seeds.
- Palindrome entries retain the native fixed validation curve and threshold crossing at the first saved evaluation above 90%. Validation and endpoint accuracy refer to the same fixed 1,024 sequences. The older Drawers and GDN summary files do not give checkpoint hashes.
- enwik8 entries keep the native validation curve and held-out test population distinct. Full test bpc and four-window diagnostic bpc measure different samples. The two values of 1.8734 in the manuscript refer to separate results.
- Initialization interventions share the deterministic 40-edge topology where specified. For table index `t` from 0 to 3, use pairs `(i, 16 + (i + t) % 16)` in ascending `i` order, including `i` when `(i - 4*t) % 16 >= 6`. The two mask-swap arms instead exchange previously sampled fixed masks between seeds 0 and 2. Optimizer interventions use peak address-group LR multipliers 0.4 or 2.5, OneCycle warmup fraction 0.30, or 1,500 steps at 16 facts before switching to 32. The orthogonal initialization preserves the Frobenius norm of each head's address projection. Short screens keep the original 15,000-step OneCycle horizon. Their 2,000-step endpoint cannot establish final performance.
- Config records are selected native scientific fields. Host orchestration, runtime executables, and checkpoints are excluded. This release's runnable configs are the files under `configs/`.
