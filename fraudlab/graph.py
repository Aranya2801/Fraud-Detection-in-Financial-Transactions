"""Graph models for Elliptic, written in plain PyTorch with sparse matrices.

The graph is small enough (203k nodes, 234k edges) for full-batch training on
a CPU, so there is no need for PyTorch Geometric. Edges are treated as
undirected for message passing.
"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp
import torch
from torch import nn


def _sym_edges(edges: np.ndarray, n: int) -> sp.csr_matrix:
    src, dst = edges
    a = sp.coo_matrix((np.ones(len(src), dtype=np.float32), (src, dst)), shape=(n, n))
    a = ((a + a.T) > 0).astype(np.float32)
    a.setdiag(0)
    a.eliminate_zeros()
    return a.tocsr()


def _to_torch(m: sp.spmatrix) -> torch.Tensor:
    m = m.tocoo()
    idx = torch.tensor(np.vstack([m.row, m.col]), dtype=torch.long)
    vals = torch.tensor(m.data, dtype=torch.float32)
    return torch.sparse_coo_tensor(idx, vals, m.shape, check_invariants=False).coalesce()


def gcn_norm(edges: np.ndarray, n: int) -> torch.Tensor:
    """D^-1/2 (A + I) D^-1/2 from Kipf and Welling (2017)."""
    a = _sym_edges(edges, n) + sp.eye(n, dtype=np.float32)
    d = np.asarray(a.sum(1)).ravel()
    dinv = sp.diags(1.0 / np.sqrt(d))
    return _to_torch(dinv @ a @ dinv)


def mean_adj(edges: np.ndarray, n: int) -> torch.Tensor:
    """Row-normalised adjacency without self loops (GraphSAGE mean aggregator).
    Isolated nodes get an all-zero row."""
    a = _sym_edges(edges, n)
    d = np.asarray(a.sum(1)).ravel()
    d[d == 0] = 1
    return _to_torch(sp.diags(1.0 / d) @ a)


def neighbour_features(x: np.ndarray, edges: np.ndarray) -> np.ndarray:
    """Mean and max of neighbours' features plus degree, for the tree models.

    This is a hand-made one-hop "message pass" that a random forest can use
    without any training on the graph.
    """
    n = x.shape[0]
    a = _sym_edges(edges, n)
    deg = np.asarray(a.sum(1)).ravel()
    mean = (sp.diags(1.0 / np.maximum(deg, 1)) @ a @ x).astype(np.float32)

    mx = np.full_like(x, -np.inf)
    rows = np.repeat(np.arange(n), np.diff(a.indptr))
    np.maximum.at(mx, rows, x[a.indices])
    mx[deg == 0] = 0.0
    return np.hstack([mean, mx, np.log1p(deg)[:, None].astype(np.float32)])


# Aggregation is linear, so A @ (X W) == (A @ X) W. The first hop is computed
# once on the raw features (`ax`) and the second hop is applied after the
# output projection, where it only has 2 columns. That makes an epoch a dense
# matmul plus a sparse product on a (n, 2) matrix, about 20x faster on CPU
# than propagating the 100-d hidden layer.

class GCN(nn.Module):
    def __init__(self, d_in, hidden=100, dropout=0.0):
        super().__init__()
        self.l1 = nn.Linear(d_in, hidden)
        self.l2 = nn.Linear(hidden, 2, bias=False)
        self.b2 = nn.Parameter(torch.zeros(2))
        self.dropout = dropout

    def embed(self, x, ax, a):
        return torch.relu(self.l1(ax))

    def forward(self, x, ax, a):
        h = nn.functional.dropout(self.embed(x, ax, a), self.dropout, self.training)
        return torch.sparse.mm(a, self.l2(h)) + self.b2


class SAGE(nn.Module):
    """Two GraphSAGE-mean layers: h' = W_self h + W_neigh mean(h_neighbours)."""

    def __init__(self, d_in, hidden=100, dropout=0.0):
        super().__init__()
        self.s1, self.n1 = nn.Linear(d_in, hidden), nn.Linear(d_in, hidden, bias=False)
        self.s2, self.n2 = nn.Linear(hidden, 2), nn.Linear(hidden, 2, bias=False)
        self.dropout = dropout

    def embed(self, x, ax, a):
        return torch.relu(self.s1(x) + self.n1(ax))

    def forward(self, x, ax, a):
        h = nn.functional.dropout(self.embed(x, ax, a), self.dropout, self.training)
        return self.s2(h) + torch.sparse.mm(a, self.n2(h))


class MLP(nn.Module):
    """Same shape as the GCN but ignores the graph."""

    def __init__(self, d_in, hidden=100, dropout=0.0):
        super().__init__()
        self.l1 = nn.Linear(d_in, hidden)
        self.l2 = nn.Linear(hidden, 2)
        self.dropout = dropout

    def embed(self, x, ax=None, a=None):
        return torch.relu(self.l1(x))

    def forward(self, x, ax=None, a=None):
        return self.l2(nn.functional.dropout(self.embed(x), self.dropout, self.training))


NETS = {"gcn": GCN, "sage": SAGE, "mlp": MLP}


def subgraph(edges: np.ndarray, keep: np.ndarray):
    """Edges among the nodes in `keep`, renumbered 0..keep.sum()-1."""
    new_id = np.full(len(keep), -1)
    new_id[keep] = np.arange(int(keep.sum()))
    src, dst = new_id[edges[0]], new_id[edges[1]]
    ok = (src >= 0) & (dst >= 0)
    return np.vstack([src[ok], dst[ok]])


ADJ = {"gcn": gcn_norm, "sage": mean_adj, "mlp": None}


def train_node_classifier(
    kind: str,
    x: np.ndarray,
    y: np.ndarray,
    edges: np.ndarray,
    train_mask: np.ndarray,
    fit_nodes: np.ndarray,
    seed: int,
    epochs: int = 1000,
    lr: float = 1e-3,
    hidden: int = 100,
    class_weight=(0.3, 0.7),
):
    """Full-batch training on the subgraph `fit_nodes`, prediction on the whole graph.

    In Elliptic no edge crosses time steps, so training on the steps 1-34
    subgraph gives exactly the same gradients as training on the full graph
    while touching a third fewer nodes. The loss uses only `train_mask`
    nodes; unlabelled nodes still pass messages.

    Defaults follow Weber et al. (2019): Adam, lr 1e-3, 1000 epochs, hidden
    size 100, cross-entropy weighted 0.3/0.7 towards the illicit class.
    Returns (illicit probability for every node, hidden embeddings).
    """
    torch.manual_seed(seed)
    make_adj = ADJ[kind]

    def tensors(keep):
        xt = torch.tensor(x[keep], dtype=torch.float32)
        if make_adj is None:
            return xt, None, None
        a = make_adj(subgraph(edges, keep), int(keep.sum()))
        return xt, torch.sparse.mm(a, xt), a

    xt, ax, a = tensors(fit_nodes)
    yt = torch.tensor(np.where(y[fit_nodes] < 0, 0, y[fit_nodes]), dtype=torch.long)
    m = torch.tensor(train_mask[fit_nodes])

    net = NETS[kind](x.shape[1], hidden)
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    loss_fn = nn.CrossEntropyLoss(weight=torch.tensor(class_weight, dtype=torch.float32))
    for _ in range(epochs):
        net.train()
        loss = loss_fn(net(xt, ax, a)[m], yt[m])
        opt.zero_grad()
        loss.backward()
        opt.step()

    net.eval()
    xt, ax, a = tensors(np.ones(len(y), dtype=bool))
    with torch.no_grad():
        prob = torch.softmax(net(xt, ax, a), dim=1)[:, 1].numpy()
        emb = net.embed(xt, ax, a).numpy()
    return prob, emb
