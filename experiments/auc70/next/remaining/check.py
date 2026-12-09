"""Проверка пересечений полей и временной границы графа."""

import numpy as np
import torch

from next.remaining.graph import BLOCK, LAG, propagate, sparse_graph, view_edges
from next.remaining.tabular import FFM, FTTransformer, offsets


def check_tabular():
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    left, right = offsets(np.array([[1, 1, 0], [0, 2, 1]]), np.array([[0, 1, 1]]), [2, 2, 1])
    np.testing.assert_array_equal(left, [[1, 3, 0], [0, 4, 5]])
    np.testing.assert_array_equal(right, [[0, 3, 5]])
    ffm = FFM(3, 3, 6, 8).to(device)
    with torch.no_grad():
        factors = ffm.factor.weight.reshape(6, 3, 6)
        factors.zero_()
        factors[1, 1, 0] = 2
        factors[3, 0, 0] = 3
    codes = torch.tensor([[1, 3, 0], [0, 3, 5]], device=device)
    torch.testing.assert_close(ffm.interactions(codes), torch.tensor([6., 0.], device=device))
    ft = FTTransformer(3, [0, 2], 6, 8).to(device)
    catalog = torch.randn((4, 8), device=device)
    item = torch.tensor([1, 3], device=device)
    dense = torch.randn((2, 3), device=device)
    for model in (ffm, ft):
        model(dense, codes, item, catalog).mean().backward()
        assert all(torch.isfinite(param.grad).all() for param in model.parameters() if param.grad is not None)
        model.eval()
        with torch.inference_mode():
            actual = model(dense, codes, item, catalog)[:1]
            expected = model(dense[:1], codes[:1], item[:1], catalog)
            torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-5)
    print(f"Пересечения полей и независимость прогнозов проверены на {device}.")


def check_graph():
    adj, left, right = sparse_graph(np.array([0, 0, 1]), np.array([0, 1, 1]), 2, 2)
    torch.testing.assert_close(adj.to_dense(), adj.to_dense().T)
    np.testing.assert_array_equal(left, [2, 1])
    np.testing.assert_array_equal(right, [1, 2])
    e = torch.arange(8, dtype=torch.float32).reshape(4, 2).requires_grad_()
    dense = adj.to_dense()
    torch.testing.assert_close(propagate(adj, e), (e + dense @ e + dense @ dense @ e) / 3.)
    propagate(adj, e).square().mean().backward()
    assert torch.isfinite(e.grad).all()

    available = BLOCK - LAG
    t = np.array([10, available - 1, available, BLOCK, BLOCK + 1])
    user = np.arange(len(t))
    item = np.arange(1, len(t) + 1)
    views = item[:, None] + 10
    y = np.array([1, 0, 1, 0, 1])
    edges, negatives = view_edges(t, user, item, views, user, y, BLOCK, available)
    np.testing.assert_array_equal(edges, [[0, 11], [1, 12], [2, 13], [0, 1]])
    np.testing.assert_array_equal(negatives, [[1, 2]])
    y[t >= available] = 1 - y[t >= available]
    prefix = t < BLOCK
    expected = view_edges(t[prefix], user[prefix], item[prefix], views[prefix], user[prefix], y[prefix],
                          BLOCK, available)
    np.testing.assert_array_equal(edges, expected[0])
    np.testing.assert_array_equal(negatives, expected[1])
    print("Метки после отсечки и просмотры из текущей минуты не попали в граф.")


if __name__ == "__main__":
    check_tabular()
    check_graph()
