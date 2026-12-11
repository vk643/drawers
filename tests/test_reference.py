import platform
import sys
import unittest

import numpy as np
import torch

from drawers import Memory, Model
from drawers.mqar import KEYS, MASK, SEEDS, batch, input_digest
from drawers.operator import (binary_addresses, block_triangular_solve, chunk_delta,
                              normalized, product_addresses, step_delta)


class ReferenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_binary_codes_weights_and_gradients(self):
        for cells in (256, 1024, 4096):
            memory = Memory(cells).double()
            z = torch.randn(1, 4, 2, 32, generator=torch.Generator().manual_seed(7),
                            dtype=torch.float64, requires_grad=True)
            z_norm = normalized(z)
            ids, weights = binary_addresses(z_norm, memory.anc_a, memory.anc_b,
                                             memory.pow2, memory.log_tau.exp())
            for head in range(4):
                for token in range(2):
                    ref_ids, ref_weights = [], []
                    for table, (a, b) in enumerate(zip(memory.anc_a[head].chunk(4),
                                                      memory.anc_b[head].chunk(4))):
                        margins = (z_norm[0, head, token, a] - z_norm[0, head, token, b]).tolist()
                        bits = len(margins)
                        code = int("".join(str(int(x > 0)) for x in margins), 2)
                        first, second = sorted(range(bits), key=lambda i: abs(margins[i]))[:2]
                        i, j = 1 << (bits - 1 - first), 1 << (bits - 1 - second)
                        ref_ids.extend(table * (cells // 4) + (code ^ m) for m in (0, i, j, i | j))
                        u, v = abs(margins[first]), abs(margins[second])
                        ref_weights.extend(torch.tensor([0, -u, -v, -u-v],
                                                        dtype=torch.float64).softmax(0).tolist())
                    self.assertEqual(ids[0, head, token].tolist(), ref_ids)
                    self.assertEqual(len(set(ref_ids)), 16)
                    ref_weights = torch.tensor(ref_weights, dtype=torch.float64)
                    torch.testing.assert_close(weights[0, head, token],
                                               ref_weights / ref_weights.norm())
            weights[..., 0].sum().backward()
            self.assertGreater(z.grad.norm().item(), 0)
            self.assertGreater(memory.log_tau.grad.abs().item(), 0)

    def test_product_exact_and_shared_init(self):
        rng = torch.Generator().manual_seed(2)
        for side in (16, 32, 64, 128, 256, 1024):
            scores = torch.randn(2, 4, side, generator=rng)
            exhaustive = product_addresses(*scores, 1)
            reduced = product_addresses(*scores, 1, reduced=True)
            torch.testing.assert_close(exhaustive, reduced)
            self.assertTrue((reduced[0].sort(-1).values.diff(dim=-1) > 0).all())
        torch.manual_seed(0)
        clean = Model()
        torch.manual_seed(0)
        control = Model(route="pk")
        for name, parameter in clean.named_parameters():
            torch.testing.assert_close(parameter, dict(control.named_parameters())[name], rtol=0, atol=0)
        self.assertEqual(sum(p.numel() for p in clean.parameters()), 1544266)
        self.assertEqual(sum(p.numel() for p in control.parameters()), 1548362)

    def test_step_chunk_recurrence_and_gradients(self):
        rng = torch.Generator().manual_seed(11)
        B, H, T, N, D = 2, 2, 37, 32, 4
        ids = torch.rand(B, H, T, N, generator=rng).argsort(-1)[..., :16]
        raw, value, beta = [torch.rand(shape, dtype=torch.float64, generator=rng).requires_grad_()
                            for shape in ((B,H,T,16), (B,H,T,D), (B,H,T))]
        weights = raw / raw.norm(dim=-1, keepdim=True)
        chunk, final = chunk_delta(ids, weights, value, beta, N, chunk=17)
        keys = weights.new_zeros(B,H,T,N).scatter(-1, ids, weights)
        state = weights.new_zeros(B,H,N,D)
        sequential = []
        for t in range(T):
            key = keys[:, :, t, :, None]
            before = (state * key).sum(-2)
            state = state + key * (beta[:, :, t, None] * (value[:, :, t] - before)).unsqueeze(-2)
            sequential.append((state * key).sum(-2))
        sequential = torch.stack(sequential, 2)
        torch.testing.assert_close(chunk, sequential)
        torch.testing.assert_close(final, state)
        inputs = (raw, value, beta)
        gradient = torch.autograd.grad(chunk.square().sum() + final.square().sum(), inputs, retain_graph=True)
        expected = torch.autograd.grad(sequential.square().sum() + state.square().sum(), inputs)
        torch.testing.assert_close(gradient, expected)
        with torch.no_grad():
            sparse = torch.zeros_like(state)
            for t in range(T):
                previous = sparse.clone()
                read = step_delta(sparse, ids[:, :, t], weights[:, :, t], value[:, :, t], beta[:, :, t])
                selected = (keys[:, :, t] != 0)
                self.assertTrue(torch.equal(sparse[~selected], previous[~selected]))
                torch.testing.assert_close(read, sequential[:, :, t])
            torch.testing.assert_close(sparse, final)

    def test_block_triangular_solve(self):
        rng = torch.Generator().manual_seed(41)
        for size in (1, 16, 17, 128):
            a = (torch.randn(2, size, size, dtype=torch.float64, generator=rng) * .03).tril(-1)
            b = torch.randn(2, size, 4, dtype=torch.float64, generator=rng)
            a.requires_grad_()
            b.requires_grad_()
            got = block_triangular_solve(a.tril(-1), b)
            want = torch.linalg.solve_triangular(a + torch.eye(size), b, upper=False, unitriangular=True)
            torch.testing.assert_close(got, want)
            grad = torch.autograd.grad(got.square().sum(), (a, b))
            ref_grad = torch.autograd.grad(want.square().sum(), (a, b))
            torch.testing.assert_close(grad[0], ref_grad[0].tril(-1))
            torch.testing.assert_close(grad[1], ref_grad[1])

    def test_decoder(self):
        tokens = torch.arange(24).reshape(2, 12)
        with torch.inference_mode():
            for route in ("drawers", "pk"):
                torch.manual_seed(3)
                model = Model(256, route).eval()
                state = model.initial_state(tokens.shape[0])
                incremental = torch.stack([model.step(t, state) for t in tokens.unbind(1)], 1)
                torch.testing.assert_close(incremental, model(tokens), rtol=2e-4, atol=2e-5)

    def test_masked_mqar_batch_structure(self):
        for facts in (1, 17, 1024, KEYS):
            with self.subTest(facts=facts):
                tokens, targets = batch(3, facts, torch.Generator().manual_seed(7))
                self.assertEqual(tokens.shape, (3, 4 * facts))
                self.assertEqual(targets.shape, tokens.shape)
                self.assertEqual(tokens.dtype, torch.int64)
                self.assertEqual(targets.dtype, torch.int64)
                keys = tokens[:, :2 * facts:2]
                values = tokens[:, 1:2 * facts:2]
                queries = tokens[:, 2 * facts::2]
                labels = targets[:, 2 * facts::2]
                self.assertTrue(((0 <= keys) & (keys < KEYS)).all())
                self.assertTrue(((KEYS <= values) & (values < MASK)).all())
                sorted_keys, key_order = keys.sort(dim=-1)
                sorted_queries, query_order = queries.sort(dim=-1)
                self.assertTrue((sorted_keys.diff(dim=-1) > 0).all())
                self.assertTrue(torch.equal(sorted_keys, sorted_queries))
                self.assertTrue(torch.equal(values.gather(1, key_order),
                                            labels.gather(1, query_order)))
                self.assertTrue((tokens[:, 2 * facts + 1::2] == MASK).all())
                self.assertTrue((targets[:, :2 * facts] == -100).all())
                self.assertTrue((targets[:, 2 * facts + 1::2] == -100).all())

    def test_masked_mqar_seeded_stream(self):
        first = torch.Generator().manual_seed(SEEDS[0])
        replay = torch.Generator().manual_seed(SEEDS[0])
        other = torch.Generator().manual_seed(SEEDS[1])
        global_state = torch.get_rng_state()
        for facts in (17, 1024):
            x, y = batch(3, facts, first)
            same_x, same_y = batch(3, facts, replay)
            other_x, _ = batch(3, facts, other)
            self.assertTrue(torch.equal(x, same_x))
            self.assertTrue(torch.equal(y, same_y))
            self.assertTrue(torch.equal(first.get_state(), replay.get_state()))
            self.assertFalse(torch.equal(x, other_x))
        self.assertTrue(torch.equal(torch.get_rng_state(), global_state))

    @unittest.skipUnless(
        platform.system() == "Darwin" and platform.machine() == "arm64"
        and sys.implementation.name == "cpython" and sys.version_info[:3] == (3, 14, 3)
        and torch.__version__ == "2.14.1"
        and torch.version.git_version == "5c4886908584029761b579af026dcfb627c84070"
        and np.__version__ == "2.5.4",
        "Archived tensor digests are verified on Apple Silicon macOS with CPython 3.14.3, "
        "PyTorch 2.14.1 (5c488690), and NumPy 2.5.4. Portable generator checks still run.",
    )
    def test_archive_input_parity(self):
        archive = {
            1024: ("8f89cf80067f3dde30410723e1808efcefe7ab0a40274c1894d43f346ed428a1",
                   "2d9e68753e3a6ad451a7528a85a467c0668af8a714aa4a8f09c3156c2ae2331c"),
            2048: ("27050bcf942bca525cb7db99988dc70bd0956af74cbedc81a9e9869e57227130",
                   "dff69cdfe8b0d1cd0fc55eeb245de35c836f9c79518fe325795ad5355d60b4a4"),
        }
        for facts, digests in archive.items():
            for seed, digest in zip(SEEDS, digests):
                x, y = batch(16, facts, torch.Generator().manual_seed(seed))
                self.assertEqual(input_digest(x, y), digest)


if __name__ == "__main__":
    unittest.main()
