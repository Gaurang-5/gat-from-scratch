"""Small PPI protocol checks that run without downloading any graphs."""

from types import SimpleNamespace
import unittest

import numpy as np
from scipy.sparse import csr_matrix
import torch
import torch.nn.functional as F

from ppi import Validation, evaluate, train_batch
from ppi_data import groups, standardize


class Batch(SimpleNamespace):
    def to(self, device):
        return self


class ToyModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.scale = torch.nn.Parameter(torch.tensor(1.0))

    def forward(self, x, edge_index):
        return self.scale * x


class PPITest(unittest.TestCase):
    def test_feature_statistics_use_training_nodes_only(self):
        x = np.array([[1., 7.], [3., 7.], [100., 14.]])
        actual = standardize(x, np.array([True, True, False]))
        np.testing.assert_allclose(actual, [[-1., 0.], [1., 0.], [98., 7.]])

    def test_small_components_stay_in_their_own_split(self):
        # Split 0 has two large components and an isolated node.
        # Split 1 has one large component and a disconnected pair.
        src, dst = [0, 1, 3, 4, 7, 8, 10], [1, 2, 4, 5, 8, 9, 11]
        adj = csr_matrix((np.ones(len(src)), (src, dst)), shape=(12, 12))
        parts = list(groups(adj, np.array([0] * 7 + [1] * 5)))
        self.assertEqual([[x.tolist() for x in split] for split in parts],
                         [[[0, 1, 2, 6], [3, 4, 5]], [[7, 8, 9, 10, 11]]])

    def test_unequal_batches_pool_label_counts(self):
        # First batch has one true positive. The next has two false
        # positives and two false negatives. Pooled F1 = 2 / (2 + 2 + 2).
        x = torch.tensor([[1., -1.], [-3., 3.], [2., -2.]])
        y = torch.tensor([[1., 0.], [1., 0.], [0., 1.]])
        batches = [Batch(x=x[:1], y=y[:1], edge_index=None),
                   Batch(x=x[1:], y=y[1:], edge_index=None)]
        loss, f1 = evaluate(ToyModel(), batches, "cpu")
        self.assertAlmostEqual(loss, F.binary_cross_entropy_with_logits(x, y).item(), places=6)
        self.assertAlmostEqual(f1, 1 / 3)

    def test_no_positives(self):
        batch = Batch(x=-torch.ones(1, 2), y=torch.zeros(1, 2), edge_index=None)
        _, f1 = evaluate(ToyModel(), [batch], "cpu")
        self.assertEqual(f1, 0)

    def test_optimizer_step(self):
        model = ToyModel()
        model.eval()
        batch = Batch(x=torch.tensor([[1., -1.]]), y=torch.tensor([[1., 0.]]), edge_index=None)
        train_batch(model, batch, torch.optim.Adam(model.parameters(), lr=0.005))
        self.assertTrue(model.training)
        self.assertGreater(model.scale.item(), 1)

    def test_patience_and_checkpoint_are_independent(self):
        model = ToyModel()
        state = Validation()
        state.update(model, 1, 0.6, 0.8)
        state.update(model, 2, 0.7, 0.7)
        self.assertEqual(state.stale, 1)
        state.update(model, 3, 0.5, 0.7)
        self.assertEqual(state.stale, 0)
        self.assertEqual(state.epoch, 1)
        state.update(model, 4, 0.55, 0.8)
        self.assertEqual(state.epoch, 4)
        state.update(model, 5, 0.65, 0.9)
        self.assertEqual(state.stale, 0)
        self.assertEqual(state.epoch, 5)
        with torch.no_grad():
            model.scale.zero_()
        self.assertEqual(state.weights["scale"].item(), 1.0)


if __name__ == "__main__":
    unittest.main()
