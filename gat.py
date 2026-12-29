"""The original Graph Attention Networks layer (Veličković et al., ICLR 2018)."""

import torch
from torch import nn
from torch.nn import functional as F


def with_self_loops(edge_index, n):
    """Input edges point from source j to destination i. Keep one loop per node."""
    src, dst = edge_index
    nodes = torch.arange(n, device=src.device)
    return torch.cat((edge_index[:, src != dst], torch.stack((nodes, nodes))), dim=1)


def neighborhood_softmax(logits, dst, n):
    """Normalize each head over edges arriving at the same node, Eq. 3."""
    entries = dst[:, None].expand_as(logits)
    maxima = logits.new_full((n, logits.size(1)), -torch.inf)
    maxima.scatter_reduce_(0, entries, logits.detach(), reduce="amax")
    weights = (logits - maxima.index_select(0, dst)).exp()
    totals = torch.zeros_like(maxima).index_add_(0, dst, weights)
    return weights / totals.index_select(0, dst)


class GraphAttention(nn.Module):
    """Multi-head attention on an edge list. The caller applies the activation."""

    def __init__(self, in_dim, out_dim, heads, concat=True, dropout=0.0):
        super().__init__()
        self.concat = concat
        self.dropout = dropout
        self.weight = nn.Parameter(torch.empty(heads, in_dim, out_dim))
        self.att_dst = nn.Parameter(torch.empty(heads, out_dim))
        self.att_src = nn.Parameter(torch.empty(heads, out_dim))
        self.bias = nn.Parameter(torch.zeros(heads, out_dim))
        for head in self.weight.unbind():
            nn.init.xavier_uniform_(head)
        for vector in (self.att_dst, self.att_src):
            nn.init.uniform_(vector, -(6 / (2 * out_dim + 1)) ** 0.5,
                             (6 / (2 * out_dim + 1)) ** 0.5)

    def project(self, x):
        heads, inputs, width = self.weight.shape
        matrix = self.weight.transpose(0, 1).reshape(inputs, heads * width)
        if x.is_sparse:
            # Sample dropout only on observed features of sparse citation graphs.
            values = F.dropout(x.values(), self.dropout, self.training)
            features = torch.sparse_coo_tensor(x.indices(), values, x.size(), is_coalesced=True)
            z = torch.sparse.mm(features, matrix)
        else:
            z = F.dropout(x, self.dropout, self.training) @ matrix
        return z.view(-1, heads, width)

    def forward(self, x, edge_index, return_attention=False):
        edges = with_self_loops(edge_index, x.size(0))
        src, dst = edges
        z = self.project(x)

        # Eq. 3: a^T [Wh_i || Wh_j] splits into two scalar products per head.
        left = (z * self.att_dst).sum(-1).index_select(0, dst)
        right = (z * self.att_src).sum(-1).index_select(0, src)
        logits = F.leaky_relu(left + right, negative_slope=0.2)
        alpha = neighborhood_softmax(logits, dst, x.size(0))
        weights = F.dropout(alpha, self.dropout, self.training)

        # Eqs. 4–6: weight neighbor features, then join or average heads.
        messages = z.index_select(0, src) * weights.unsqueeze(-1)
        out = torch.zeros_like(z).index_add_(0, dst, messages) + self.bias
        out = out.flatten(1) if self.concat else out.mean(dim=1)
        return (out, (edges, alpha)) if return_attention else out


class CitationGAT(nn.Module):
    """Two-layer classifier for Cora, CiteSeer and PubMed."""

    def __init__(self, in_dim, classes, output_heads=1):
        super().__init__()
        self.hidden = GraphAttention(in_dim, 8, 8, dropout=0.6)
        self.output = GraphAttention(64, classes, output_heads, concat=False, dropout=0.6)

    def forward(self, x, edge_index):
        hidden = F.elu(self.hidden(x, edge_index))
        return self.output(hidden, edge_index)


class PPIGAT(nn.Module):
    """Inductive classifier with a skip connection around the middle layer."""

    def __init__(self):
        super().__init__()
        self.first = GraphAttention(50, 256, 4)
        self.middle = GraphAttention(1024, 256, 4)
        self.output = GraphAttention(1024, 121, 6, concat=False)

    def forward(self, x, edge_index):
        h = F.elu(self.first(x, edge_index))
        h = F.elu(self.middle(h, edge_index) + h)
        return self.output(h, edge_index)
