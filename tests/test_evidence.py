"""Check the published aggregate evidence against its retained raw records."""

import gzip
import json
from pathlib import Path
from statistics import median
import unittest


ROOT = Path(__file__).resolve().parents[1]


def read_json(path):
    return json.loads((ROOT / path).read_text())


class EvidenceTests(unittest.TestCase):
    def test_masked_mqar_counts_and_matching_inputs(self):
        data = read_json("evidence/masked-mqar.json")
        self.assertEqual(data["evaluation_seeds"], [915001, 915002])
        self.assertEqual(data["sequences_per_evaluation_seed"], 16)
        fingerprints = {}
        pairs = {}
        for arm in data["arms"]:
            cells, seed = arm["cells_per_head"], arm["training_seed"]
            router = arm["router"]
            key = cells, seed
            arms = pairs.setdefault(key, {})
            self.assertNotIn(router, arms)
            arms[router] = set(arm["scores"])
            self.assertRegex(arm["checkpoint_sha256"], r"^[0-9a-f]{64}$")
            self.assertEqual(arm["optimizer_steps"], 15000)
            suffix = f"-seed{seed}" if seed else ""
            cfg = read_json(f"configs/{router}-{cells}{suffix}.json")
            self.assertEqual((cfg["route"], cfg["cells"], cfg["seed"], cfg["steps"]),
                             (router, cells, seed, arm["optimizer_steps"]))
            for load, score in arm["scores"].items():
                n = int(load)
                counts = score["counts_by_seed"]
                self.assertEqual([len(c) for c in counts], [16, 16])
                self.assertTrue(all(isinstance(x, int) and 0 <= x <= n for c in counts for x in c))
                self.assertAlmostEqual(100 * sum(map(sum, counts)) / (32 * n),
                                       score["recall_percent"], places=10)
                if cells != 256:
                    hashes = score["inputs_sha256"]
                    self.assertEqual(len(hashes), 2)
                    for digest in hashes:
                        self.assertRegex(digest, r"^[0-9a-f]{64}$")
                    self.assertEqual(hashes, fingerprints.setdefault(load, hashes))
        self.assertEqual(set(pairs), {(256, 0), (1024, 0), (1024, 1), (1024, 2),
                                      (4096, 0), (4096, 1), (4096, 2)})
        for arms in pairs.values():
            self.assertEqual(set(arms), {"drawers", "pk"})
            self.assertEqual(arms["drawers"], arms["pk"])


    def test_supplement_endpoints_and_pairing(self):
        data = read_json("evidence/manuscript-supplement.json")
        masked = read_json("evidence/masked-mqar.json")
        partial = masked["sdm_partial_256_seed0"]
        self.assertEqual((partial["step"], partial["planned_steps"]), (14500, 15000))
        self.assertEqual(len(partial["scores"]), 11)

        repeat = data["mqar_seed0_repeat"]
        self.assertTrue(repeat["same_seed_repeat"])
        self.assertEqual(repeat["step"], 15000)
        self.assertEqual(len(repeat["scores"]), 11)

        continuation = data["mqar_seed2_continuation"]
        self.assertEqual(len(continuation["arms"]), 16)
        fingerprints = {}
        for arm in continuation["arms"]:
            self.assertEqual(arm["step"], 500)
            self.assertEqual(arm["batch"] * arm["training_facts"], 4096)
            for load, row in arm["scores"].items():
                self.assertEqual(row["inputs_sha256"], fingerprints.setdefault(load, row["inputs_sha256"]))

        for arm in data["palindrome"]["arms"].values():
            curve = arm["accuracy_by_step"]
            self.assertEqual(curve[-1][0], 10000)
            self.assertEqual(next(step for step, accuracy in curve if accuracy > 0.9),
                             arm["first_recorded_step_above_90_percent"])
        enwik8 = data["enwik8"]
        for arm in (*enwik8["main"].values(), *enwik8["ablations"].values()):
            self.assertEqual(arm["validation_bpc_by_step"][-1][0], 24000)
            self.assertEqual(arm["train_tokens"], 98_304_000)

        with gzip.open(ROOT / "evidence" / data["frozen_diagnostics_archive"], "rt") as stream:
            diagnostics = json.load(stream)
        self.assertEqual(set(diagnostics), {"seed_spread", "address_learning", "self_copy", "reverse_readout"})

    def test_decode_rounds(self):
        data = read_json("evidence/decode-components.json")
        self.assertEqual(len(data["results"]), 12)
        for condition in data["results"]:
            for timing in condition["timing"].values():
                raw = timing["round_us"]
                self.assertEqual(len(raw), data["rounds"])
                self.assertAlmostEqual(median(raw), timing["median_us"])
                self.assertGreaterEqual(timing["iqr_us"], 0)

        historical = read_json("evidence/decode-full-historical.json")
        for conditions in historical["benchmark"].values():
            for routers in conditions.values():
                for timing in routers.values():
                    raw = timing["raw_ns_by_round"]
                    self.assertEqual(len(raw), historical["repeats"])
                    self.assertAlmostEqual(median(median(r) for r in raw) / 1_000_000,
                                           timing["median_ms_per_step"], places=6)
