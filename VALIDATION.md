# Release candidate validation

Tested on Apple Silicon with macOS 15.7.3, CPython 3.14.3, PyTorch 2.14.1, NumPy 2.5.4, setuptools 84.2.1 and Apple Clang 17.0.0. The Python dependencies were installed into a new environment. The installed package imported in isolated Python mode.

- Six CPU unit tests passed. These cover checked binary addresses and weights, unique routes at all three capacities, exact reduced PK selection, seed-matched parameter initialization, block solve and recurrence gradients, untouched rows, and incremental logit parity.
- On a fixed 2 × 20 token CPU input, shared parameters and buffers, and native FP32 model logits, were bit-identical against the archival snapshot for both routers at 256, 1,024 and 4,096 cells. Only buffers used by this implementation are retained. The archive comparison uses initialization, without bundled checkpoints.
- Both archived held-out input/target hashes matched at 1,024 and 2,048 facts for both evaluator seeds.
- A two-step CPU train, checkpoint and score smoke passed on each router, with finite losses.
- CPU compiled and MPS component checks passed at 256, 1,024, 4,096, 16,384, 65,536 and 1,048,576 cells per head. The full B=1 incremental model passed its 8-token logit and argmax check on both devices at 256, 1,024 and 4,096 cells. The MPS path uses native PyTorch operations. These short checks do not supply timing claims.

Full-length training, CUDA, and other operating systems were outside this validation.

## Release candidate 0.1.0rc2

A fresh Git checkout on Apple Silicon built both a wheel and a source archive using CPython 3.14.3 and setuptools 84.2.1. The wheel imported in isolated Python mode with PyTorch 2.14.1 and NumPy 2.5.4.

- Eight unit tests passed, including regeneration of archived Masked MQAR recall from per-sequence correct counts, matching archived fingerprints across arms where available, and recomputing decode medians from raw rounds.
- Two-step CPU train, checkpoint and score smoke passed for each router. The smoke checks the workflow on a tiny synthetic task. Its recall is not a benchmark measurement.
- A separate four-step CPU check with a 2-to-4-fact curriculum interrupted each router before the second checkpoint save. Resuming the saved step-one checkpoint reproduced the uninterrupted step-four model, optimizer and scheduler state, CPU RNG and data RNG exactly.
- The standalone quick decode benchmark passed its selector and eight-token incremental-model parity checks on CPU and MPS at 256, 1,024 and 4,096 cells/head. These were smoke runs on initialized weights.
- The Git tree, history, wheel, and source archive were screened for common credential and private-host/path signatures and unexpected artifact types. The source archive includes the configs, tests, citation metadata, and evidence. The wheel supplies the library and CLI.

No full retraining was performed for this release candidate. The archived results and historical timings are separate from these acceptance checks.

## Release 0.1.1

The [reproduction smoke workflow](.github/workflows/checks.yml) exercises Linux x86-64 CPU at the dependency floors (Python 3.12, PyTorch 2.8.0, NumPy 2.0.0), Linux x86-64 CPU at the archival package versions, and the Apple Silicon archival environment. Each job runs the unit suite and both two-step train-and-score smokes. These are compatibility checks on the specified configurations. They do not measure benchmark recall or establish full-length training, CUDA, or general platform support.

The exact archived fingerprint test has a verified-runtime guard. The generator is unchanged. All jobs check the generated key/value pairs, query permutation, masks and labels, and repeatability with a seeded local generator.
