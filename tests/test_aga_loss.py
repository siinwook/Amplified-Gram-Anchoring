"""CPU checks for the teacher target and the direction of gradient flow."""
import unittest

import torch
import torch.nn.functional as F

from src.aga_loss import AmplifiedGramLoss


def criterion(h):
    return AmplifiedGramLoss(b=0.4, alpha=8.0, max_iter=h, tol=1e-4)


class TestAmplifiedGramLoss(unittest.TestCase):
    def test_threshold_and_endpoints(self):
        x = torch.tensor([-1.0, -0.1, 0.0, 0.4, 0.5, 0.8, 1.0], dtype=torch.float64)
        y = criterion(0).nonlin_proj(x)
        torch.testing.assert_close(y[:4], x[:4], rtol=0, atol=0)
        torch.testing.assert_close(y[-1], x[-1])
        self.assertTrue((y[4:6] > x[4:6]).all().item())
        self.assertTrue((y[1:] >= y[:-1]).all().item())

    def test_correction_on_amplified_target(self):
        # Adjacent vectors are similar, but the outer pair is below threshold.
        x = torch.tensor([[[0.8, -0.6], [1.0, 0.0], [0.8, 0.6]]], dtype=torch.float64)
        gram = x @ x.transpose(-1, -2)
        plain = criterion(0)
        target = plain.nonlin_proj(gram)
        torch.testing.assert_close(plain.higham(target), target, atol=0, rtol=0)
        corrected = criterion(10)
        result = corrected.higham(target)
        torch.testing.assert_close(result, result.transpose(-1, -2))
        diag = result.diagonal(dim1=-2, dim2=-1)
        torch.testing.assert_close(diag, torch.ones_like(diag))
        self.assertTrue(1 <= corrected.last_iters <= 10)
        before = torch.linalg.eigvalsh(target).min().item()
        after = torch.linalg.eigvalsh(result).min().item()
        print(f"Minimum eigenvalue on synthetic target: {before:.6g} -> {after:.6g}")
        self.assertLess(before, 0.0)
        self.assertGreater(after, before)  # This example need not reach exact PSD.

    def test_student_gradient_and_frozen_target(self):
        for h in (0, 10):
            with self.subTest(h=h):
                s = torch.tensor([[[1., 0.], [0., 1.], [0.6, 0.8]]], requires_grad=True)
                t = torch.tensor([[[0., 1.], [0.6, 0.8], [1., 0.]]], requires_grad=True)
                fn = criterion(h)
                loss, stats = fn(s, t)
                self.assertTrue(torch.isfinite(loss).item())
                if h == 0:
                    a, b = (F.normalize(v.detach(), dim=-1) for v in (s, t))
                    expected = F.mse_loss(a @ a.mT, fn.nonlin_proj(b @ b.mT))
                    torch.testing.assert_close(loss.detach(), expected)
                    self.assertEqual(stats["higham_iters"], 0)
                loss.backward()
                self.assertIsNone(t.grad)
                self.assertIsNotNone(s.grad)
                self.assertTrue(torch.isfinite(s.grad).all().item())
                self.assertGreater(s.grad.norm().item(), 0.0)


if __name__ == "__main__":
    unittest.main()
