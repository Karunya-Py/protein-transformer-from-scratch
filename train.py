import time
from pathlib import Path

import cupy as cp
import numpy as np
from model import MASK_ID, UNK_ID, Model, softmax, token_to_id

# HYPERPARMS
DATA_FILE = Path(__file__).parent / "data/ras_superfamily/sequences.txt"
RUN_ID = "ras_superfamily"
EPOCHS = 22
BATCH_SIZE = 16
LR = 1e-3
MAX_LEN = 256
EVAL_EVERY = 200

rng = np.random.default_rng(0)


def load_data():
    with open(DATA_FILE) as f:
        seqs = [line.strip() for line in f]
    # DISCARDING THE PROTINES WITH LEN GREATER THAN MAX AND CONVERTING EACH SEQ INTO NUMIRICAL INDEX
    seqs = [np.array([token_to_id.get(a, UNK_ID) for a in s]) for s in seqs if len(s) <= MAX_LEN]

    # USING Jaccard Similarity TO GROUP THE SIMILAR PROTINES 
    chunks = np.zeros((len(seqs), 23 ** 3), dtype=np.float32)
    for i, s in enumerate(seqs):
        indices = s[:-2] * 529 + s[1:-1] * 23 + s[2:]
        chunks[i, indices] = 1
    shared = chunks @ chunks.T
    size = chunks.sum(axis=1)
    similar = shared / (size[:, None] + size - shared) > 0.3

    # USING THAT TO MAKE SURE NO SIMMILAR PROTINES END UP IN BOTH 
    group = np.arange(len(seqs))
    while True:
        new = np.array([group[row].min() for row in similar]) # SOUNDS CONFUSING BUT SIMPLY TAKES A ROW FROM SIMILAR WHICH IS A MATRIX WHICH STORES WHICH OTHER PROTINES ARE SIMILAR WITH IT IN ITS ROWS EX 1ST ROW RELATIONS WITH ALL OTHER USES THAT ROW AS INDICES FIND SMALLEST ID 
        if (new == group).all():
            break
        group = new

    val_groups, n_val = [], 0
    for g in rng.permutation(np.unique(group)):
        count = np.sum(group == g)
        if n_val + count <= 0.08 * len(seqs):
            val_groups.append(g)
            n_val += count
    is_val = np.isin(group, val_groups)
    return ([s for s, v in zip(seqs, is_val) if not v],
            [s for s, v in zip(seqs, is_val) if v])


def mask(ids, rng):
    """Hide 15% of the letters. Returns the new sequence and the hidden positions."""
    hidden = rng.choice(len(ids), size=max(1, int(0.15 * len(ids))), replace=False)
    masked = ids.copy()
    masked[hidden] = MASK_ID
    return masked, hidden


def loss_and_grad(logits, ids, hidden):
    """Cross-entropy on the hidden positions. The gradient is P - Y there, 0 elsewhere."""
    hidden_gpu = cp.asarray(hidden)
    probs = softmax(logits[hidden_gpu])
    rows, answers = cp.arange(len(hidden)), cp.asarray(ids[hidden])
    # the derived cross entropy loss 
    loss = -cp.mean(cp.log(probs[rows, answers] + 1e-12))
    accuracy = cp.mean(probs.argmax(axis=1) == answers)
    probs[rows, answers] -= 1
    grad = cp.zeros_like(logits)
    grad[hidden_gpu] = probs / len(hidden)
    return float(loss), float(accuracy), grad


def get_layers(model):
    layers = []
    for part in model.components:
        layers += part.layers if hasattr(part, "layers") else [part]
    return layers


class Adam:
    """m = average gradient, v = average squared gradient. Step by m / sqrt(v)."""

    def __init__(self, layers):
        self.layers, self.t = layers, 0
        self.m = [{k: cp.zeros_like(p) for k, p in l.params.items()} for l in layers]
        self.v = [{k: cp.zeros_like(p) for k, p in l.params.items()} for l in layers]

    def step(self, lr):
        self.t += 1
        for layer, m, v in zip(self.layers, self.m, self.v):
            for k, g in layer.grads.items():
                m[k] = 0.9 * m[k] + 0.1 * g
                v[k] = 0.999 * v[k] + 0.001 * g * g
                m_fixed = m[k] / (1 - 0.9 ** self.t)
                v_fixed = v[k] / (1 - 0.999 ** self.t)
                layer.params[k] -= lr * m_fixed / (cp.sqrt(v_fixed) + 1e-8)


def evaluate(model, seqs):
    val_rng = np.random.default_rng(1)
    scores = []
    for ids in seqs:
        masked, hidden = mask(ids, val_rng)
        logits, _ = model.forward(masked)
        scores.append(loss_and_grad(logits, ids, hidden)[:2])
    return np.mean(scores, axis=0)


def main():
    train_seqs, val_seqs = load_data()
    print(f"{len(train_seqs)} training proteins, {len(val_seqs)} validation proteins")

    model = Model(D_MODEL=64, N_HEADS=4, N_BLOCKS=4, seq_len=512, id=RUN_ID)
    adam = Adam(get_layers(model))
    best = evaluate(model, val_seqs)[0]
    scores = []

    steps = EPOCHS * len(train_seqs) // BATCH_SIZE
    print(f"{EPOCHS} epochs = {steps} steps", flush=True)
    for step in range(1, steps + 1):
        start = time.perf_counter()
        model.zero_grad()
        for i in rng.choice(len(train_seqs), BATCH_SIZE, replace=False):
            ids = train_seqs[i]
            masked, hidden = mask(ids, rng)
            logits, _ = model.forward(masked)
            loss, accuracy, grad = loss_and_grad(logits, ids, hidden)
            model.backward(grad / BATCH_SIZE)
            scores.append((loss, accuracy))
        adam.step(LR)

        if step % EVAL_EVERY == 0:
            loss, acc = np.mean(scores, axis=0)
            val_loss, val_acc = evaluate(model, val_seqs)
            print(f"step {step}: train {loss:.3f} ({acc:.1%}), val {val_loss:.3f} ({val_acc:.1%})", flush=True)
            scores = []
            if val_loss < best:
                best = val_loss
                model.save()
        end = time.perf_counter()
        print(f"Iteration: {step} Time taken: {end - start:.4f}", flush=True)

    print(f"done, best val loss {best:.3f}")


if __name__ == "__main__":
    main()
