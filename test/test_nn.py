import torch
from micrograd.engine import Value
from micrograd.nn import MLP


def test_mlp():
    x = [1.0, -1.0]
    n = MLP(2, [16, 16, 1])

    assert isinstance(n(x), Value)
    assert len(n.parameters()) == 337