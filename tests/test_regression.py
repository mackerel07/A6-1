"""Additional invariants outside the 28 central-difference checks."""
import io
import struct
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from core import Tensor
from data_loader import batches, download_archive, read_images, read_labels
from nn import cross_entropy_with_logits, bce_with_logits
from optim import Adam, SGD


class Regression(unittest.TestCase):
    def test_scalar_sum_and_zero_power(self):
        with np.errstate(divide='raise', invalid='raise'):
            x = Tensor(0.)
            (x**0).backward()
            self.assertEqual(x.grad, 0)
            x.sum(axis=0).backward()
            self.assertEqual(x.grad, 1)

    def test_shared_once_then_fresh_graph(self):
        x = Tensor([2., 3.])
        a = x*x
        loss = (a+a*3).sum()
        self.assertIs(a._prev[0], a._prev[1])
        with patch.object(a, '_backward', wraps=a._backward) as call:
            loss.backward()
            call.assert_called_once()
        np.testing.assert_array_equal(x.grad, [16., 24.])
        opt = SGD([x, x], lr=.125)
        opt.step()
        opt.zero_grad()
        (x*5).sum().backward()
        np.testing.assert_array_equal(x.data, [0., 0.])
        np.testing.assert_array_equal(x.grad, [5., 5.])
        with self.assertRaises(ValueError):
            a.backward(np.ones((1, 2)))

    def test_broadcast_shapes(self):
        x = Tensor(np.ones((2, 3, 4)))
        b = Tensor(np.ones((1, 3, 1)))
        y = (x+b).mean(axis=(-1, 0))
        y.backward([1., 2., 3.])
        np.testing.assert_array_equal(b.grad, np.array([1, 2, 3]).reshape(1, 3, 1))
        for t in [x, b, y]:
            self.assertEqual(t.grad.shape, t.data.shape)

    def test_softmax_dense_jacobian_and_ce(self):
        x = Tensor([[1000., 999., -1000.]])
        with np.errstate(over='raise', invalid='raise', divide='raise'):
            y = x.softmax()
            p = y.data[0]
            g = np.array([.3, -.2, .8])
            y.backward(g[None, :])
            np.testing.assert_allclose(x.grad[0], (np.diag(p)-np.outer(p,p)) @ g)
            x.zero_grad()
            ce = cross_entropy_with_logits(x, [2])
            ce.backward()
            np.testing.assert_allclose(x.grad[0], p - [0., 0., 1.])
            self.assertTrue(np.isfinite(ce.data))
            z = Tensor([1000., -1000.])
            bce_with_logits(z, [0., 1.]).backward()
            np.testing.assert_array_equal(z.grad, [.5, -.5])

    def test_adam_per_tensor_history(self):
        params = [Tensor([1., -2.]), Tensor([[0.], [3.]])]
        opt = Adam(params, lr=.01, weight_decay=.02)
        history = [[], []]
        for step in range(1, 4):
            opt.zero_grad()
            expected = []
            for i, p in enumerate(params):
                np.testing.assert_array_equal(p.grad, np.zeros_like(p.data))
                p.grad.flat[:] = [(-1)**step * (i+1), 0.]
                history[i].append(p.grad + .02*p.data)
                # Direct weighted sums, independent of the optimizer recurrence.
                a = np.stack(history[i])
                def moment(beta, order):
                    return np.average(a**order, axis=0, weights=beta**np.arange(step)[::-1])
                mh, sh = moment(.9, 1), moment(.999, 2)
                expected.append((p.data-.01*mh/(np.sqrt(sh)+1e-8), mh, sh))
            opt.step()
            self.assertEqual(opt.t, step)
            for i, (data, mh, sh) in enumerate(expected):
                np.testing.assert_allclose(params[i].data, data, atol=1e-14, rtol=1e-12)
                np.testing.assert_allclose(opt.m[i], mh*(1-.9**step))
                np.testing.assert_allclose(opt.s[i], sh*(1-.999**step))

    def test_corrupt_idx_and_download(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td)/'bad'
            for header in [(2051,1,14,56), (2049,1,28,28), (2051,2,28,28)]:
                p.write_bytes(struct.pack('>IIII', *header) + bytes(784))
                with self.assertRaises(ValueError):
                    read_images(p)
            p.write_bytes(struct.pack('>II', 2049, 1) + bytes([10]))
            with self.assertRaises(ValueError):
                read_labels(p)
            dest = Path(td)/'bad.gz'
            with patch('urllib.request.urlopen', side_effect=[OSError(), io.BytesIO(b'bad')]) as fetch:
                with self.assertRaises(OSError):
                    download_archive('test_labels', dest)
                self.assertEqual(fetch.call_count, 2)
                self.assertFalse(dest.exists())

    def test_shuffle_pairing(self):
        x = np.arange(19)
        chunks = list(batches(x, 3*x, 8, np.random.default_rng(42)))
        self.assertEqual([len(a) for a, b in chunks], [8, 8, 3])
        order = np.concatenate([a for a, b in chunks])
        self.assertFalse(np.array_equal(order, x))
        np.testing.assert_array_equal(np.sort(order), x)
        for a, b in chunks:
            np.testing.assert_array_equal(3*a, b)


if __name__ == '__main__':
    unittest.main()
