import torch
from micrograd.engine import Value
from micrograd.nn import MLP

def test_basic():

    x = Value(-4.0)
    z = 2 * x + 2 + x
    q = z.relu() + z * x
    h = (z * z).relu()
    y = h + q + q * x
    y.backward()
    xmg, ymg = x, y

    x = torch.Tensor([-4.0]).double()
    x.requires_grad = True
    z = 2 * x + 2 + x
    q = z.relu() + z * x
    h = (z * z).relu()
    y = h + q + q * x
    y.backward()
    xpt, ypt = x, y

    # forward pass went well
    assert ymg.data == ypt.data.item()
    # backward pass went well
    assert xmg.grad == xpt.grad.item()


def test_eoin():
    x = Value(12.0)
    a = 2*x + 5
    b = 7*a + 5*x + 8
    y = a * b + x
    y.backward()
    xmg, ymg = x, y

    x = torch.Tensor([12.0]).double()
    x.requires_grad = True
    a = 2*x + 5
    b = 7*a + 5*x + 8
    y = a * b + x
    y.backward()
    xpt, ypt = x, y

    # forward pass went well
    assert ymg.data == ypt.data.item()
    # backward pass went well
    assert xmg.grad == xpt.grad.item()



    