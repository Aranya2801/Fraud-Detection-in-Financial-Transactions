import numpy as np
import torch

from fraudlab.graph import gcn_norm, mean_adj, neighbour_features, subgraph, train_node_classifier


def _path_graph():
    # 0 - 1 - 2   and an isolated node 3; edges given in one direction only
    return np.array([[0, 1], [1, 2]]), 4


def test_gcn_norm_is_symmetric_with_self_loops():
    edges, n = _path_graph()
    a = gcn_norm(edges, n).to_dense()
    assert torch.allclose(a, a.T)
    assert a[3, 3] == 1.0  # isolated node keeps only itself
    assert a[0, 1] > 0 and a[1, 0] > 0
    # D^-1/2 (A+I) D^-1/2 for node 0 (deg 2) and node 1 (deg 3)
    assert torch.isclose(a[0, 1], torch.tensor(1 / np.sqrt(6), dtype=torch.float32))


def test_mean_adj_rows_sum_to_one_or_zero():
    edges, n = _path_graph()
    a = mean_adj(edges, n).to_dense()
    assert torch.allclose(a.sum(1), torch.tensor([1.0, 1.0, 1.0, 0.0]))


def test_neighbour_features():
    edges, n = _path_graph()
    x = np.array([[1.0], [2.0], [4.0], [8.0]], dtype=np.float32)
    f = neighbour_features(x, edges)
    mean, mx, logdeg = f[:, 0], f[:, 1], f[:, 2]
    assert mean.tolist() == [2.0, 2.5, 2.0, 0.0]
    assert mx.tolist() == [2.0, 4.0, 2.0, 0.0]
    assert np.allclose(np.expm1(logdeg), [1, 2, 1, 0])


def test_subgraph_renumbers():
    edges = np.array([[0, 2, 3], [1, 3, 4]])
    keep = np.array([True, True, False, True, True])
    assert subgraph(edges, keep).tolist() == [[0, 2], [1, 3]]


def test_gcn_uses_the_graph():
    """Labels depend only on the neighbour's feature, so an MLP can't learn
    them but a GCN can."""
    rng = np.random.default_rng(0)
    n_pairs = 300
    signal = rng.integers(0, 2, n_pairs)
    x = np.zeros((2 * n_pairs, 1), dtype=np.float32)
    x[1::2, 0] = signal * 2 - 1          # odd nodes carry the signal
    y = np.zeros(2 * n_pairs, dtype=np.int64)
    y[0::2] = signal                      # even nodes are labelled by their partner
    y[1::2] = -1
    edges = np.vstack([np.arange(0, 2 * n_pairs, 2), np.arange(1, 2 * n_pairs, 2)])
    train = np.zeros(2 * n_pairs, bool)
    train[0 : n_pairs : 2] = True         # first half of the even nodes
    test = np.zeros(2 * n_pairs, bool)
    test[n_pairs::2] = True
    everything = np.ones(2 * n_pairs, bool)

    accs = {}
    for kind in ("mlp", "gcn", "sage"):
        p, _ = train_node_classifier(kind, x, y, edges, train, everything, seed=0, epochs=200, lr=0.05,
                                     hidden=8, class_weight=(0.5, 0.5))
        accs[kind] = ((p[test] > 0.5) == y[test]).mean()
    assert accs["mlp"] < 0.7
    assert accs["gcn"] > 0.95
    assert accs["sage"] > 0.95
