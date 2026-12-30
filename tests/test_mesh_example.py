"""Synthetic formula checks. The standard-library examples also run without torch."""

import math
import unittest

try:
    import torch
except ImportError:
    torch = None

if torch is not None:
    from scripts.mesh_example import AnchoredGBR, penalties, phase_features, toy_mesh


@unittest.skipUnless(torch is not None, "PyTorch is optional for the mesh example")
class MeshExampleTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(3)
        self.v0, self.faces, self.modes, self.support = toy_mesh()

    def test_encoding_and_anchor(self):
        phase = self.v0.new_tensor([0.35, 0, 1])
        x = phase_features(phase)
        self.assertEqual(tuple(x.shape), (3, 9))
        torch.testing.assert_close(x[:, 0], phase)
        torch.testing.assert_close(x[1, 1:], x[2, 1:])
        model = AnchoredGBR(self.v0, self.modes)
        rms2 = model.basis.square().sum(-1).mean(-1)
        torch.testing.assert_close(rms2, torch.ones_like(rms2))
        vertices, a, residual = model(phase)
        torch.testing.assert_close(vertices[1], self.v0)
        torch.testing.assert_close(a[1], torch.zeros_like(a[1]))
        torch.testing.assert_close(residual[1], torch.zeros_like(residual[1]))
        torch.testing.assert_close(model(phase[:1])[0], vertices[:1])
        with self.assertRaises(ValueError):
            AnchoredGBR(self.v0, torch.zeros_like(self.modes))

    def test_gradients_with_and_without_modes(self):
        for rank in (0, 2):
            with self.subTest(rank=rank):
                model = AnchoredGBR(self.v0, self.modes[:rank])
                v, a, _ = model(self.v0.new_tensor([0, 0.3]))
                self.assertEqual(tuple(a.shape), (2, rank))
                torch.testing.assert_close(v[0], self.v0)
                terms = penalties(model, self.faces, self.support)
                self.assertEqual(set(terms), {"acc", "per", "corr", "res", "sup"})
                if rank == 0:
                    self.assertEqual(terms["acc"].item(), 0)
                    self.assertGreater(terms["res"].item(), 0)
                sum(terms.values()).backward()
                for param in model.parameters():
                    self.assertIsNotNone(param.grad)
                    self.assertTrue(torch.isfinite(param.grad).all())

    def test_static_and_periodic_motion(self):
        model = AnchoredGBR(self.v0, self.modes)
        with torch.no_grad():
            for param in model.parameters():
                param.zero_()
            for term in penalties(model, self.faces, self.support).values():
                self.assertEqual(term.item(), 0)
            model.global_head.weight[0, 1] = 1  # sin(2 pi phase)
            terms = penalties(model, self.faces, self.support)
            self.assertAlmostEqual(terms["per"].item(), 0)
            self.assertGreater(terms["corr"].item(), 0)
            scale = 4 * math.sin(math.pi / 64)**2 * 64**2
            self.assertAlmostEqual(terms["acc"].item(), scale**2 * 32 / (2 * 63))

    def test_linear_mode_normalisation(self):
        # A translation of 2 mm per cycle has squared speed 4. Endpoint
        # mismatch contributes 4 from vertices and 4 from the coefficient.
        translation = torch.zeros_like(self.modes[:1])
        translation[:, :, 2] = 3
        model = AnchoredGBR(self.v0, translation)
        with torch.no_grad():
            for param in model.parameters():
                param.zero_()
            model.global_head.weight[0, 0] = 2
            terms = penalties(model, self.faces, self.support)
            self.assertEqual(terms["acc"].item(), 0)
            self.assertEqual(terms["per"].item(), 8)
            self.assertEqual(terms["corr"].item(), 4)
            self.assertEqual(terms["res"].item(), 0)
            self.assertAlmostEqual(terms["sup"].item(), 2 * sum((i / 64)**2 for i in range(65)) / 65)

    def test_residual_edge_average_and_full_support(self):
        class LocalRamp(torch.nn.Module):
            def forward(self, x):
                # xyz followed by raw phase and eight harmonic features.
                return x[..., :3] * x[..., 3:4] * x.new_tensor([1, 0, 0])

        model = AnchoredGBR(self.v0, self.modes[:0])
        model.local_head = LocalRamp()
        terms = penalties(model, self.faces[:2], torch.ones_like(self.support))
        # Four edges cross x=0. Count the fifth, shared edge just once.
        mean_square = sum((i / 64)**2 for i in range(65)) / 65
        self.assertAlmostEqual(terms["res"].item(), (1 + 16 / 5) * mean_square)
        self.assertEqual(terms["sup"].item(), 0)
        self.assertEqual(terms["per"].item(), 1)
        self.assertEqual(terms["corr"].item(), 1)


if __name__ == "__main__":
    unittest.main()
