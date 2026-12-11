# Drawers Memory

Drawers is a neural memory that stores values in addressable cells and updates a small set of cells for each token. On the archived Masked MQAR task at 4,096 cells per head and 4,096 held-out facts, mean recall across three matched seeds was **69.23% for Drawers** and **62.50% for PK-strong**. Drawers led in two pairs and trailed in one.

Each head selects **16 distinct cells per token**. Drawers selects four cells in each of four tables. **PK-strong** is a matched control that selects the global top 16 from summed scores over two learned subkey banks. Both reuse their selected cells for reading and writing and share the same memory update and backbone.

Companion software for *Drawers: Margin-Routed Sparse Mutable Memory with Binary Addresses* by Viacheslav Kliuchnikov. The synthetic Masked MQAR task requires no downloaded data or pretrained weights.

## Operator

For each token and head, project to 32 features and divide by their mean absolute value plus 10⁻⁶. In each of four disjoint tables, fixed coordinate pairs define signed margins `u[j] = z[a[j]] − z[b[j]]`. Their signs give the binary home address. Take all subsets of the two smallest absolute margins, XOR the corresponding bits, and add the table offset. This selects four distinct cells per table and 16 per head, with 6, 8, or 10 bits per table at 256, 1,024, or 4,096 cells per head. The four candidates need not be the four cheapest masks over the entire table.

Each candidate's logit is minus the sum of its flipped absolute margins divided by the learned positive temperature. Normalize within each table, then divide the concatenated 16 weights by their L2 norm. The resulting zero-padded vector `k` is tied for reading and writing. For state `M` of shape cells × value width, compute

```text
p     = kᵀ M
β     = sigmoid(Wβ x + bβ)
M_new = M + β k (v − p)ᵀ
y     = kᵀ M_new
```

The head output uses affine RMS normalization and an input-dependent sigmoid gate. State starts at zero for each sequence. The sparse incremental implementation accesses only the selected rows. The parallel research trainer uses a dense representation of the sparse keys and chunked triangular solves up to the supplied capacities, so its training time and memory are capacity dependent.

PK-strong keeps the same body, tied update, state size, and 16 touches. It replaces candidate IDs and their local logits with exact global top-16 summed dot products from two learned subkey banks, one 16-dimensional half per factor. It applies global softmax and unit L2. At 256/1,024/4,096 cells it adds 4,096/8,192/16,384 learned parameters across the two layers. The benchmark can select exactly from the two factor top-16 lists, without materializing the full product grid. Ties at selection boundaries can produce equally scored alternatives.

## Install and reproduce

The package requires Python 3.12+, PyTorch 2.8+, and NumPy 2.0+. These are dependency floors. See [validation](VALIDATION.md) for checked configurations. MPS commands require Apple Silicon and an MPS-enabled PyTorch build. The CPU component benchmark requires a C++17 compiler.

```sh
python -m pip install .
python -m unittest discover -s tests -v
drawers-mqar smoke --output runs/smoke
```

The smoke runs two tiny optimizer steps and one held-out load for each router. It verifies the train/checkpoint/score path.

### Historical input fingerprints

The exact archived input/target test runs on Apple Silicon macOS with CPython 3.14.3, PyTorch 2.14.1 (build `5c488690`), and NumPy 2.5.4. Use [the archival requirements](requirements-archive.txt) to install those dependency versions (`python -m pip install -r requirements-archive.txt`). The file pins Python packages. Select CPython 3.14.3 and check the PyTorch build separately.

Other environments skip the exact hash comparison and still test the task structure, query masks and labels, and deterministic replay within the same runtime. Seeds specify a local generator stream. Matching seed and package version numbers do not guarantee identical tensors across platforms. The original generator and archived scores are preserved.

```sh
drawers-mqar train --config configs/drawers-1024.json --device mps --output runs/drawers-1024
drawers-mqar score --checkpoint runs/drawers-1024/resume.pt --output runs/drawers-1024/heldout.json
```

The unsuffixed configs at 256, 1,024 and 4,096 cells use seed 0. Use the paired `-seed1` and `-seed2` configs at 1,024 and 4,096 cells. All use two layers, four heads, width 128, batch 64, 15,000 updates with 16 → 32 → 64 facts (switch after steps 1,000 and 2,000), clipped AdamW and a 0.001 peak OneCycle schedule. Use a separate output directory per run. Resume with `--resume` and the same config and output directory. Anchor and product-subkey seeds are derived deterministically from the training seed. Held-out scoring defaults to CPU, 16 sequences each from seeds 915001 and 915002, at 64–4,096 facts. It scores query-key predictions only. Each query is followed by a fixed mask token. Scores include per-sequence counts and input/target hashes. Capacities are physical cells per head. Loads are facts per sequence.

## Benchmarks

```sh
python benchmarks/decode.py --device cpu --sizes 256 1024 4096 --full-decode --output cpu.json
python benchmarks/decode.py --device mps --sizes 256 1024 4096 --full-decode --output mps.json
```

The component benchmark supports up to 1,048,576 cells per head and separately times projection, PK factor scoring, selectors, and the sparse recurrent step. CPU selectors are compiled C++17. MPS uses PyTorch GPU operations, warmed and synchronized, with exact reduced PK selection. Component timers report medians, IQRs, and all rounds. `--full-decode` times the complete incremental Masked MQAR body using initialized weights, checks logits against its parallel forward, and supports `--batch`. It includes framework and kernel dispatch overhead. Use `--quick` for install verification and `--state-cap-mib` to bound allocation.

## Archived results

These are 15,000-step Masked MQAR results from the original training archive. The [machine-readable evidence](evidence/README.md) includes every available load, per-sequence correct counts, checkpoint hashes, and input fingerprints where recorded. The small public smoke verifies the code path. It does not rerun these training jobs.

| Cells/head | Training seed | Held-out facts | Drawers recall | PK-strong recall |
|---:|---:|---:|---:|---:|
| 256 | 0 | 2,048 | 12.778% | 29.880% |
| 1,024 | 0 | 4,096 | 28.666% | 32.973% |
| 1,024 | 1 | 4,096 | 17.117% | 22.110% |
| 1,024 | 2 | 4,096 | 13.100% | 23.314% |
| 4,096 | 0 | 4,096 | 81.522% | 67.921% |
| 4,096 | 1 | 4,096 | 71.883% | 59.693% |
| 4,096 | 2 | 4,096 | 54.281% | 59.884% |

At 4,096 cells and 4,096 facts, Drawers leads on seeds 0 and 1 and PK-strong leads on seed 2. The original training curriculum reaches 64 facts per sequence. Long-load recall measures extrapolation from that curriculum.

The archived M4 CPU component test found lower compiled binary-selector latency than compiled exact PK-selector latency at every tested capacity. In the separate 256-cell frozen full-model comparison, optimized PK decoded faster. These measurements cover different operations and implementations. The full-model result used an existing PyTorch binary router and a compiled PK selector. The present benchmark's full-decode mode uses freshly initialized weights and checks parity against its parallel forward.

The runnable package covers the clean operator, the same-body PK router control, and synthetic Masked MQAR. The evidence supplements provide archived scores and native recipe fields for the manuscript's other experiments, including SDM, Palindrome, enwik8, the seed-0 repeat, and seed-2 continuation. Those archives are for inspection and table reconstruction. They require the original research harness and checkpoints to rerun. See [provenance](PROVENANCE.md) and [validation](VALIDATION.md).

## License

Drawers Memory is distributed under the [MIT License](LICENSE). See [attribution](ATTRIBUTION.md) for research credits and dependency information.
