# Source and protocol provenance

The standalone implementation follows an archival project snapshot. The references below name historical project files and immutable source IDs for reproducibility. The archive itself is not a dependency.

| Release component | Archive record |
|---|---|
| Binary weights and tied sparse delta, PK-strong, token shift and model | `models.py` from source commit `ed3eb460fe6768be175f22d3ef703eb072ce20a3`, SHA-256 `f49e22e1f5110cadd563099639cf3031bc36f5746ec94cb7147f99663aa1df26` |
| Generator and 15k curriculum | `train.py` from that snapshot, SHA-256 `51799f805d44f6ace65e292139f86ef40fa06849da1fc6538fe2e86d9bc1dcd6` |
| Archived held-out scoring protocol | `notes/archreview/fwd_mqar_eval.py`, SHA-256 `536f651e6c6b7ed371df511ed27e5f103f5422d28d9c5d0f4ee86a6e0a3777a4` |
| Matched 256-cell seed-0 scores | Forensics report commit `24abc3b`. Drawers A checkpoint SHA-256 `9aaf206cb9ed6191b6790deace1c1d0d123e1c2fe379a2ab3400b5a1202bb690`. PK-strong checkpoint SHA-256 `2cade2bc53e2f58567250aaf0ef104369a30995012f457523babcdc7dd6b9388`. |
| 1,024 and 4,096-cell archived held-out rows | Drawers-1024 `f046b142576cbb67f2369f194ee9b79a863d842c1db2f79d93b4bb7ccba727af`, PK-1024 `62156a13f3b2bd0ea19d4a3f6ace84bea5d3013e4a064f382eab9ee74d72e38a`, Drawers-4096 `e830429605e4a92e5fdc768be3f123e7a3aa9ed6da7cfe8e8ab90e932558f675` (checkpoint SHA-256). |
| Compiled selector and component benchmark | `router.cc` and `scale_decode.py` from project commit `34422d62de5acbccaf41514d03fa286c22db29cf`. The standalone driver drops host orchestration and adds full-model decode. |

The tests verify the stored input/target fingerprints for both held-out seeds at 1,024 and 2,048 facts. The reference recurrence, decoder, and optimized selector have independent checks. The configs reproduce the model and experimental protocol. They do not promise bitwise identical retraining across hardware, framework versions, or ties. Archived full runs, their checkpoints, and their machine-specific scheduling machinery are outside the package. The completed 4,096-cell PK runs and the additional paired seeds at 1,024 and 4,096 cells are included as archived scores in `evidence/masked-mqar.json`. The table's older checkpoint references remain useful for seed-0 provenance.

## Evidence exports

- `evidence/masked-mqar.json` retains per-sequence correct counts, available matched input/target fingerprints, step and checkpoint hashes, and the SHA-256 of each original receipt or report. The 256-cell export includes seven native loads from the original Drawers and PK score artifacts. The frozen parity report cross-checks three overlapping loads. The older score artifacts do not contain the later capacity fingerprint fields. The separate SDM receipt includes matched input fingerprints and is explicitly partial at 14,500 updates.
- `evidence/decode-components.json` retains the raw timing rounds from archive commit `5c2b00c`, with the machine identified by chip.
- `evidence/decode-full-historical.json` retains the separate checkpoint-decoder timing stream and parity data. Its source IDs and original archive hash identify the historical protocol. The public benchmark is a standalone implementation with a different full-decode workload.
- The exports omit absolute paths, host identifiers, queue settings and checkpoints. The original archive is private. The manuscript itself is maintained separately.

## Companion manuscript

*Drawers: Margin-Routed Sparse Mutable Memory with Binary Addresses*, Viacheslav Kliuchnikov, December 10, 2026.

- PDF SHA-256: `fa203eeb6cfc03b8a192bc38b2f8a02790647f0ab282375c91c7c11e87be94e6`.
- TeX SHA-256: `f5319b9cf29e4cd0cb39d7477a0010231c11dbbb9c614d171cd07ce47c4a2df4`.
- All 368 numeric entries in the twelve manuscript tables were checked against this repository's evidence at the manuscript's reported precision. The checks include the original capacity sweeps, the 256-cell comparison, the initialization factorial, Palindrome, selector and other component costs, enwik8 baselines and ablations, frozen readout, and continuation.
- The [archive supplement](evidence/README.md) records the pinned-runtime repeat, the fixed and progressive continuation blocks, and native enwik8 and Palindrome config fields and validation curves. It also distinguishes the original 15k checkpoints from the same-seed repeat and exploratory continuation.
- The additional records support auditing the manuscript. Executable reproduction in this package is limited to the Drawers/PK Masked MQAR configurations and benchmark entrypoints described in the README. Checkpoint and source receipt hashes identify archived bytes, which are kept outside the public tree.
