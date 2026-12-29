"""Prepare Stanford's GraphSAGE archive following PetarV-/GAT/utils/process_ppi.py."""

from functools import lru_cache
import hashlib
import io
import json
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
import torch
from torch_geometric.data import Data


URL = "https://snap.stanford.edu/graphsage/ppi.zip"
SHA256 = "53aeb76e54fd41b645e7edb48b62929240b89839495396b048086fd212503fbd"


def archive(root):
    path = Path(root) / "PPI" / "ppi.zip"
    if path.exists():
        content = path.read_bytes()
    else:
        with urlopen(URL, timeout=120) as response:
            content = response.read()
    if hashlib.sha256(content).hexdigest() != SHA256:
        raise ValueError(f"Unexpected PPI archive checksum at {path}. Check the file against {URL}")
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)
    return ZipFile(io.BytesIO(content))


def standardize(x, train_mask):
    """Fit each feature's mean and population standard deviation on training nodes."""
    train = x[train_mask]
    std = train.std(axis=0)
    return (x - train.mean(axis=0)) / np.where(std > 0, std, 1)


def groups(adj, split):
    """Keep each large component and attach tiny ones to its split's first graph."""
    _, component = connected_components(adj, directed=False)
    tiny = np.bincount(component)[component] <= 2
    for code in np.unique(split):
        members = split == code
        ids = np.unique(component[members & ~tiny])
        component[members & tiny] = ids[0]
        yield [np.flatnonzero(members & (component == k)) for k in ids]


@lru_cache(maxsize=1)
def load_ppi(root):
    with archive(root) as z:
        graph = json.loads(z.read("ppi/ppi-G.json"))
        ids = json.loads(z.read("ppi/ppi-id_map.json"))
        labels = json.loads(z.read("ppi/ppi-class_map.json"))
        features = np.load(io.BytesIO(z.read("ppi/ppi-feats.npy")), allow_pickle=False)

    nodes = graph["nodes"]
    keys = [str(node["id"]) for node in nodes]
    split = np.array([2 if n["test"] else 1 if n["val"] else 0 for n in nodes])
    x = standardize(features[[ids[k] for k in keys]], split == 0).astype(np.float32)
    y = np.array([labels[k] for k in keys], dtype=np.float32)
    if x.shape != (56944, 50) or y.shape != (56944, 121):
        raise ValueError("Unexpected PPI feature or label dimensions")

    src = np.array([e["source"] for e in graph["links"]])
    dst = np.array([e["target"] for e in graph["links"]])
    if np.any(split[src] != split[dst]):
        raise ValueError("PPI has an edge crossing a split boundary")
    # The undirected archive stores each pair once. The model adds self-loops.
    adj = csr_matrix((np.ones(len(src), dtype=bool), (src, dst)), shape=(len(nodes),) * 2)
    adj = adj.maximum(adj.T)
    adj.setdiag(False)
    adj.eliminate_zeros()
    result = {}
    expected = [("train", 20, 44906), ("val", 2, 6514), ("test", 2, 5524)]
    for (name, count, size), parts in zip(expected, groups(adj, split)):
        if len(parts) != count or sum(map(len, parts)) != size:
            raise ValueError(f"Unexpected PPI {name} split")
        result[name] = []
        for idx in parts:
            edges = np.stack(adj[idx][:, idx].nonzero()).astype(np.int64)
            result[name].append(Data(x=torch.from_numpy(x[idx]), y=torch.from_numpy(y[idx]),
                                     edge_index=torch.from_numpy(edges)))
    return result
