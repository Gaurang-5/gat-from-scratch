"""Protocol checks on a toy graph. No network access required."""

from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from train import Config, train


def toy_graph():
    return SimpleNamespace(
        x=torch.eye(4).to_sparse().coalesce(),
        edge_index=torch.tensor([[0, 1, 2], [1, 2, 3]]),
        y=torch.tensor([0, 1, 0, 1]),
        train_mask=torch.tensor([True, True, False, False]),
        val_mask=torch.tensor([False, False, True, False]),
        test_mask=torch.tensor([False, False, False, True]),
    )


class CitationProtocol(unittest.TestCase):
    def test_test_labels_do_not_change_training_or_selection(self):
        graph = toy_graph()
        a, first = train(graph, 2, Config(), seed=5, epochs=6, patience=3)
        graph.y[graph.test_mask] = 0
        b, second = train(graph, 2, Config(), seed=5, epochs=6, patience=3)
        self.assertEqual(a["best_epoch"], b["best_epoch"])
        self.assertEqual(a["trace"], b["trace"])
        self.assertEqual(a["test_correct"] + b["test_correct"], 1)
        for p, q in zip(first.parameters(), second.parameters()):
            torch.testing.assert_close(p, q, rtol=0, atol=0)

    def test_checkpoint_uses_validation_then_visits_test_once(self):
        graph = toy_graph()
        # Epoch 3 improves loss but loses accuracy. Epoch 4 wins the accuracy tie.
        metrics = [(0.9, 0), (0.7, 1), (0.4, 0), (0.6, 1), (0.8, 0), (0.1, 1)]
        with patch("train.evaluate", side_effect=metrics) as evaluate:
            result, _ = train(graph, 2, Config(), seed=2, epochs=20, patience=2)
        self.assertEqual(result["epochs"], 5)
        self.assertEqual(result["best_epoch"], 4)
        self.assertEqual(evaluate.call_count, 6)
        for call in evaluate.call_args_list[:-1]:
            self.assertIs(call.args[2], graph.val_mask)
        self.assertIs(evaluate.call_args.args[2], graph.test_mask)


if __name__ == "__main__":
    unittest.main()
