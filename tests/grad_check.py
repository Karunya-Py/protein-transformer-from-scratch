import sys
import tempfile
from pathlib import Path

import cupy as cp
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import model as m

STEP = 1e-6
SAMPLES_PER_PARAM = 40
TOLERANCE = 1e-4


def all_layers(net):
    layers = []
    for component in net.components:
        layers.extend(component.layers if hasattr(component, "layers") else [component])
    return layers


def loss(net, ids, masked, targets):
    logits, _ = net.forward(ids)
    p = m.softmax(logits)
    return -float(cp.mean(cp.log(p[masked, targets]))), p


def main():
    rng = np.random.default_rng(0)
    with tempfile.TemporaryDirectory() as tmp:
        m.FILE_PATH = Path(tmp)
        net = m.Model(D_MODEL=16, N_HEADS=2, N_BLOCKS=2, seq_len=10, seed=1, id="grad_check")

        # float64 so the finite differences are accurate; bigger random weights so every path matters
        for layer in all_layers(net):
            for name in layer.params:
                layer.params[name] = layer.params[name].astype(cp.float64) + cp.asarray(rng.normal(0, 0.3, layer.params[name].shape))
                layer.grads[name] = cp.zeros_like(layer.params[name])

        ids = cp.array([5, 7, m.MASK_ID, 9, m.MASK_ID, 12, 4, m.PAD_ID, m.PAD_ID, m.PAD_ID])
        masked = cp.array([2, 4])
        targets = cp.array([8, 15])

        _, p = loss(net, ids, masked, targets)
        grad_logits = cp.zeros_like(p)
        grad_logits[masked] = p[masked]
        grad_logits[masked, targets] -= 1
        grad_logits /= len(masked)

        net.zero_grad()
        net.backward(grad_logits)

        worst = 0.0
        for layer in all_layers(net):
            for name, param in layer.params.items():
                errors = []
                for n, idx in enumerate(np.ndindex(param.shape)):
                    if n >= SAMPLES_PER_PARAM:
                        break
                    old = float(param[idx])
                    param[idx] = old + STEP
                    loss_plus, _ = loss(net, ids, masked, targets)
                    param[idx] = old - STEP
                    loss_minus, _ = loss(net, ids, masked, targets)
                    param[idx] = old

                    numeric = (loss_plus - loss_minus) / (2 * STEP)
                    analytic = float(layer.grads[name][idx])
                    errors.append(abs(numeric - analytic) / max(1e-8, abs(numeric) + abs(analytic)))
                error = max(errors)
                worst = max(worst, error)
                print(f"{layer.name:24s} {name:20s} max relative error {error:.1e}")

    print(f"\nworst relative error: {worst:.1e}")
    if worst > TOLERANCE:
        print("FAILED")
        sys.exit(1)
    print("PASSED")


if __name__ == "__main__":
    main()
