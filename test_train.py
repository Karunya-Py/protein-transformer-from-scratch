"""Run with: python -m pytest test_train.py"""
import cupy as cp
import numpy as np
import pytest

import model as model_module
import train


@pytest.fixture
def layers_and_model(tmp_path, monkeypatch):
    monkeypatch.setattr(model_module, "FILE_PATH", tmp_path)
    model = model_module.Model(16, 2, 2, 64, id="test")
    return train.get_layers(model), model


def test_gradients_match_finite_differences(layers_and_model):
    layers, model = layers_and_model
    rng = np.random.default_rng(0)
    for layer in layers:
        for k, p in layer.params.items():
            layer.params[k] = p.astype(cp.float64) + cp.asarray(rng.normal(0, 0.2, p.shape))
            layer.grads[k] = cp.zeros(p.shape)
    ids = rng.integers(3, 23, 40)
    masked, hidden = train.mask(ids, rng)

    def run():
        return train.loss_and_grad(model.forward(masked)[0], ids, hidden)

    model.backward(run()[2])
    for layer in layers:
        for k, p in layer.params.items():
            nudge = cp.asarray(1e-5 * rng.normal(size=p.shape))
            p += nudge
            up = run()[0]
            p -= 2 * nudge
            down = run()[0]
            p += nudge
            assert (up - down) / 2 == pytest.approx(float(cp.sum(layer.grads[k] * nudge)), rel=1e-4, abs=1e-12)


def test_adam_matches_pytorch(layers_and_model):
    torch = pytest.importorskip("torch")
    layers, _ = layers_and_model
    adam = train.Adam(layers)
    rng = np.random.default_rng(0)
    theirs = [(l, k, torch.nn.Parameter(torch.tensor(p.get()))) for l in layers for k, p in l.params.items()]
    optimizer = torch.optim.Adam([p for _, _, p in theirs], lr=0.01)
    for _ in range(10):
        for layer, k, p in theirs:
            layer.grads[k][...] = cp.asarray(rng.normal(size=p.shape))
            p.grad = torch.tensor(layer.grads[k].get())
        adam.step(0.01)
        optimizer.step()
    for layer, k, p in theirs:
        np.testing.assert_allclose(layer.params[k].get(), p.detach().numpy(), atol=1e-5)
