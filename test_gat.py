"""Check sparse GAT against the original equations on a small directed graph."""

import unittest

import torch
from torch.nn import functional as F

from gat import CitationGAT, GraphAttention, PPIGAT


def dense_reference(layer, x, edges, concat):
    """Compute every ordered pair explicitly, with receivers in rows."""
    n = len(x)
    mask = torch.eye(n, dtype=torch.bool)
    mask[edges[1], edges[0]] = True
    outputs, coefficients = [], []
    for weight, dst, src, bias in zip(
        layer.weight, layer.att_dst, layer.att_src, layer.bias
    ):
        z = x @ weight
        pairs = torch.cat(
            (z[:, None].expand(n, n, -1), z[None, :].expand(n, n, -1)), dim=-1
        )
        scores = F.leaky_relu(pairs @ torch.cat((dst, src)), negative_slope=0.2)
        alpha = scores.masked_fill(~mask, -torch.inf).softmax(dim=1)
        outputs.append(alpha @ z + bias)
        coefficients.append(alpha)
    result = torch.cat(outputs, dim=-1) if concat else torch.stack(outputs).mean(0)
    return result, torch.stack(coefficients, dim=-1)


class GraphAttentionTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(29)
        self.x = torch.randn(5, 3, dtype=torch.float64, requires_grad=True)
        # Node 0 has a repeated loop, node 1 receives from 0 and 2, node 4 is isolated.
        self.edges = torch.tensor([[0, 0, 0, 2, 1, 3], [0, 0, 1, 1, 3, 2]])

    def test_outputs_attention_and_gradients_match_dense_equations(self):
        for concat in (True, False):
            with self.subTest(concat=concat):
                layer = GraphAttention(3, 4, 2, concat=concat).double()
                with torch.no_grad():
                    layer.bias.normal_()
                actual, (edges, alpha) = layer(self.x, self.edges, return_attention=True)
                expected, dense = dense_reference(layer, self.x, self.edges, concat)
                torch.testing.assert_close(actual, expected)
                torch.testing.assert_close(alpha, dense[edges[1], edges[0]])
                inputs = (self.x, *layer.parameters())
                probe = torch.randn_like(expected)
                observed = torch.autograd.grad(actual, inputs, probe)
                reference = torch.autograd.grad(expected, inputs, probe)
                for grad, target in zip(observed, reference):
                    torch.testing.assert_close(grad, target)

    def test_self_loops_and_incoming_probabilities(self):
        layer = GraphAttention(3, 4, 2).double()
        _, (edges, alpha) = layer(self.x, self.edges, return_attention=True)
        src, dst = edges
        self.assertEqual(sorted(src[src == dst].tolist()), list(range(5)))
        self.assertEqual(edges.size(1), 9)
        for node in range(5):
            total = alpha[dst == node].sum(dim=0)
            torch.testing.assert_close(total, torch.ones_like(total))
        self.assertEqual(alpha[dst == 4].tolist(), [[1.0, 1.0]])

    def test_relabeling_nodes_and_reordering_edges(self):
        layer = GraphAttention(3, 4, 2, dropout=0.6).double().eval()
        new_id = torch.tensor([4, 0, 3, 1, 2])
        permuted = layer(self.x[new_id.argsort()], new_id[self.edges.flip(1)])
        torch.testing.assert_close(permuted[new_id], layer(self.x, self.edges))

    def test_stable_softmax_for_large_scores(self):
        layer = GraphAttention(3, 4, 2).double()
        with torch.no_grad():
            layer.weight.fill_(1.0)
            layer.att_src.fill_(1000.0)
            layer.att_dst.fill_(1000.0)
        x = self.x.abs()
        result, (_, alpha) = layer(x, self.edges, return_attention=True)
        self.assertTrue(torch.isfinite(alpha).all())
        self.assertTrue(torch.isfinite(result).all())

    def test_sparse_features_match_dense_projection_and_weight_gradients(self):
        layer = GraphAttention(3, 4, 2, dropout=0.6).double().eval()
        x = self.x.detach().relu()
        dense = layer(x, self.edges)
        sparse = layer(x.to_sparse().coalesce(), self.edges)
        torch.testing.assert_close(sparse, dense)
        dense_grad = torch.autograd.grad(dense.square().sum(), layer.weight)
        sparse_grad = torch.autograd.grad(sparse.square().sum(), layer.weight)
        torch.testing.assert_close(sparse_grad, dense_grad)

    def test_classifier_output_shapes(self):
        with torch.no_grad():
            for heads in (1, 8):
                model = CitationGAT(3, 7, output_heads=heads).eval()
                self.assertEqual(model(self.x.float(), self.edges).shape, (5, 7))
            ppi = PPIGAT().eval()
            self.assertEqual(ppi(torch.randn(5, 50), self.edges).shape, (5, 121))


if __name__ == "__main__":
    unittest.main()
