"""
The same transformer encoder as model.py, but in PyTorch.

model.py is the from-scratch version: every forward and backward pass written by
hand in CuPy, one protein at a time. This file is the control group. Same
architecture, same hyperparameters, same masked-language-model task, but letting
autograd do the derivatives and processing a whole batch at once.

Three things it does:

    python model-pytorch.py parity    # same weights + same input as model.py -> same numbers?
    python model-pytorch.py train     # train from scratch (see HYPERPARAMS below)
    python model-pytorch.py train --steps 20 --device cpu    # quick smoke run

`parity` is the one that matters for trusting the hand-written version. It loads
the .npz checkpoints written by model.py into this model, runs one sequence
through both, and compares logits, attention maps, and every parameter gradient.
If the hand-derived backward pass is right, the gradients agree to float32 noise.

Differences from model.py that are deliberate:
  - batched. model.py does one sequence per forward pass; here sequences are
    padded to the longest in the batch and the pad positions are masked out of
    both attention and the loss.
  - nn.Linear stores its weight transposed relative to model.py's `x @ W`, so
    loading a checkpoint transposes. See load_scratch_weights.
  - no CuPy, so this runs on a CPU-only machine.

Nothing else differs: pre-norm blocks, learned positional table, GELU (tanh
approximation, same constants), no biases on Q/K/V/O, LayerNorm eps 1e-5,
weights initialised from N(0, 0.02).
"""
import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# --------------------------------------------------------------------------
# Vocabulary. Kept in sync with model.py by hand (and checked in parity mode),
# rather than imported, so this file does not need CuPy or a GPU to run.
# --------------------------------------------------------------------------
amino_acids = [
    'A', 'R', 'N', 'D', 'C', 'Q', 'E', 'G', 'H', 'I',
    'L', 'K', 'M', 'F', 'P', 'S', 'T', 'W', 'Y', 'V',
]
special_tokens = ['[PAD]', '[MASK]', '[UNK]']
alphabet = special_tokens + amino_acids

token_to_id = {token: i for i, token in enumerate(alphabet)}
id_to_token = {i: token for i, token in enumerate(alphabet)}

PAD_ID = token_to_id['[PAD]']
MASK_ID = token_to_id['[MASK]']
UNK_ID = token_to_id['[UNK]']
VOCAB_SIZE = len(alphabet)

IGNORE_ID = -100  # what cross_entropy skips: every position we are not asking about

# --------------------------------------------------------------------------
# HYPERPARAMS. Same numbers as train.py so the two runs are comparable.
# --------------------------------------------------------------------------
DATA_FILE = Path(__file__).parent / "data/ras_superfamily/sequences.txt"
SCRATCH_WEIGHTS = Path(__file__).parent / "weights/ras_superfamily"
OUT_DIR = Path(__file__).parent / "weights-pytorch"

D_MODEL = 64
N_HEADS = 4
N_BLOCKS = 4
SEQ_LEN = 512        # size of the positional table, not the batch length
MAX_LEN = 256        # proteins longer than this are dropped, as in train.py
EPOCHS = 22
BATCH_SIZE = 16
LR = 1e-3
MASK_FRACTION = 0.15
EVAL_EVERY = 200
SEED = 36            # weight init, matching model.py
DATA_SEED = 0        # split + batch order + masking, matching train.py


# --------------------------------------------------------------------------
# Building blocks
# --------------------------------------------------------------------------
def gelu(x):
    """
    The tanh approximation of GELU, with the exact constants model.py uses.

    torch.nn.functional.gelu(x, approximate="tanh") is the same function; it uses
    sqrt(2/pi) = 0.7978845 where model.py rounds to 0.7979. Spelling it out here
    keeps parity mode comparing the architecture rather than that rounding.
    """
    return 0.5 * x * (1.0 + torch.tanh(0.7979 * (x + 0.044715 * x * x * x)))


class MultiHeadSelfAttention(nn.Module):
    """
    Standard scaled dot-product attention, every position free to look at every
    other one in both directions (this is an encoder, there is no causal mask).

    Shapes, for batch B, length N, model width D, H heads of size D/H:
        x            (B, N, D)
        Q, K, V      (B, H, N, D/H)   after splitting the heads
        scores       (B, H, N, N)
        out          (B, N, D)        heads concatenated, then projected by Wo
    """

    def __init__(self, d_model, n_heads):
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError("dim not div by heads")
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        # bias=False to match model.py, which is a bare `x @ W` with no bias term
        self.Wq = nn.Linear(d_model, d_model, bias=False)
        self.Wk = nn.Linear(d_model, d_model, bias=False)
        self.Wv = nn.Linear(d_model, d_model, bias=False)
        self.Wo = nn.Linear(d_model, d_model, bias=False)

    def split_heads(self, t):
        """(B, N, D) -> (B, H, N, D/H). Each head gets its own slice of the width."""
        B, N, _ = t.shape
        return t.view(B, N, self.n_heads, self.head_dim).transpose(1, 2)

    def forward(self, x, pad_mask=None):
        B, N, _ = x.shape

        Q = self.split_heads(self.Wq(x))
        K = self.split_heads(self.Wk(x))
        V = self.split_heads(self.Wv(x))

        # how much each position wants to read from each other position
        scores = (Q @ K.transpose(-2, -1)) / math.sqrt(self.head_dim)

        if pad_mask is not None:
            # pad_mask is (B, N) and True where the token is padding. Padding is
            # masked as a *key* (nobody reads from it); broadcasting over the
            # query axis does that. Same -1e9 trick as model.py.
            scores = scores.masked_fill(pad_mask[:, None, None, :], -1e9)

        attention = torch.softmax(scores, dim=-1)

        # blend the value vectors, then put the heads back side by side
        out = attention @ V
        out = out.transpose(1, 2).reshape(B, N, self.d_model)

        # attention is returned because it is the actual research output:
        # (B, H, N, N) maps to compare against real 3D contacts
        return self.Wo(out), attention


class FeedForward(nn.Module):
    """64 -> 256 -> GELU -> 64, applied to each position independently."""

    def __init__(self, d_model, d_ff):
        super().__init__()
        self.fc1 = nn.Linear(d_model, d_ff)
        self.fc2 = nn.Linear(d_ff, d_model)

    def forward(self, x):
        return self.fc2(gelu(self.fc1(x)))


class EncoderBlock(nn.Module):
    """
    Pre-norm block: normalise, do the work, add the input back.

        x = x + attention(ln1(x))
        x = x + feedforward(ln2(x))

    Pre-norm (rather than the post-norm of the original paper) because the
    residual path stays clean, which makes the gradients behave at depth.
    """

    def __init__(self, d_model, n_heads, d_ff):
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model, eps=1e-5)
        self.attention = MultiHeadSelfAttention(d_model, n_heads)
        self.ln2 = nn.LayerNorm(d_model, eps=1e-5)
        self.ffnn = FeedForward(d_model, d_ff)

    def forward(self, x, pad_mask=None):
        attention_out, attention_weights = self.attention(self.ln1(x), pad_mask)
        x = x + attention_out
        x = x + self.ffnn(self.ln2(x))
        return x, attention_weights


class ProteinTransformer(nn.Module):
    """
    ids -> embeddings -> N encoder blocks -> final norm -> one logit per token.

    The positional table is learned, not sinusoidal, same as model.py.
    """

    def __init__(self, d_model=D_MODEL, n_heads=N_HEADS, n_blocks=N_BLOCKS,
                 seq_len=SEQ_LEN, vocab_size=VOCAB_SIZE, seed=SEED):
        super().__init__()
        self.config = {
            "D_MODEL": d_model, "N_HEADS": n_heads, "D_HEAD": d_model // n_heads,
            "DFF": 4 * d_model, "N_BLOCKS": n_blocks, "VOCAB_SIZE": vocab_size,
            "seq_len": seq_len, "seed": seed,
        }
        self.seq_len = seq_len
        self.token_table = nn.Embedding(vocab_size, d_model, padding_idx=None)
        self.positional_encoding = nn.Parameter(torch.empty(seq_len, d_model))
        self.blocks = nn.ModuleList(
            EncoderBlock(d_model, n_heads, 4 * d_model) for _ in range(n_blocks)
        )
        self.final_ln = nn.LayerNorm(d_model, eps=1e-5)
        self.output_head = nn.Linear(d_model, vocab_size)
        self.reset_parameters(seed)

    def reset_parameters(self, seed):
        """N(0, 0.02) for every weight, zeros for biases: model.py's scheme."""
        generator = torch.Generator().manual_seed(seed)
        for name, p in self.named_parameters():
            if p.dim() >= 2 or name == "positional_encoding":
                with torch.no_grad():
                    p.copy_(torch.normal(0.0, 0.02, p.shape, generator=generator))
            elif "bias" in name:
                nn.init.zeros_(p)
            # LayerNorm weight/bias keep PyTorch's ones/zeros, as in model.py

    def forward(self, ids, pad_mask=None):
        """
        ids       (B, N) int64 token ids
        pad_mask  (B, N) bool, True on padding. Inferred from PAD_ID if omitted.
        returns   logits (B, N, vocab), attention maps [(B, H, N, N)] per block
        """
        if ids.dim() == 1:            # allow a single sequence, like model.py
            ids = ids.unsqueeze(0)
        if pad_mask is None:
            pad_mask = ids.eq(PAD_ID)
        N = ids.shape[1]
        if N > self.seq_len:
            raise ValueError(f"sequence of {N} longer than positional table {self.seq_len}")

        x = self.token_table(ids) + self.positional_encoding[:N]

        attention_maps = []
        for block in self.blocks:
            x, attention_weights = block(x, pad_mask)
            attention_maps.append(attention_weights)

        return self.output_head(self.final_ln(x)), attention_maps

    def save(self, folder):
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        torch.save(self.state_dict(), folder / "model.pt")
        (folder / "config.json").write_text(json.dumps(self.config, indent=4))


# --------------------------------------------------------------------------
# Loading the from-scratch checkpoints, for the parity check
# --------------------------------------------------------------------------
def load_scratch_weights(model, folder=SCRATCH_WEIGHTS):
    """
    Copy the per-layer .npz files model.py writes into this model.

    The only fiddly part is the transposes. model.py computes `x @ W` with W
    shaped (in, out); nn.Linear computes `x @ weight.T` with weight shaped
    (out, in). So every matrix gets transposed on the way in.
    """
    folder = Path(folder)
    saved = json.loads((folder / "config.json").read_text())
    for key in ("D_MODEL", "N_HEADS", "N_BLOCKS", "VOCAB_SIZE", "seq_len"):
        if saved[key] != model.config[key]:
            raise ValueError(f"config mismatch on {key}: {saved[key]} vs {model.config[key]}")

    def npz(name):
        with np.load(folder / f"{name}.npz") as data:
            return {k: torch.from_numpy(data[k].copy()) for k in data.files}

    with torch.no_grad():
        embeddings = npz("embeddings")
        model.token_table.weight.copy_(embeddings["token_table"])
        model.positional_encoding.copy_(embeddings["positional_encoding"])

        for i, block in enumerate(model.blocks):
            ln1, ln2 = npz(f"block_{i}_ln1"), npz(f"block_{i}_ln2")
            block.ln1.weight.copy_(ln1["gamma"]); block.ln1.bias.copy_(ln1["beta"])
            block.ln2.weight.copy_(ln2["gamma"]); block.ln2.bias.copy_(ln2["beta"])

            attention = npz(f"block_{i}_attention")
            block.attention.Wq.weight.copy_(attention["Wq"].T)
            block.attention.Wk.weight.copy_(attention["Wk"].T)
            block.attention.Wv.weight.copy_(attention["Wv"].T)
            block.attention.Wo.weight.copy_(attention["Wo"].T)

            ffnn = npz(f"block_{i}_ffnn")
            block.ffnn.fc1.weight.copy_(ffnn["ffnn_w1"].T)
            block.ffnn.fc1.bias.copy_(ffnn["ffnn_b1"])
            block.ffnn.fc2.weight.copy_(ffnn["ffnn_w2"].T)
            block.ffnn.fc2.bias.copy_(ffnn["ffnn_b2"])

        final_ln = npz("final_ln")
        model.final_ln.weight.copy_(final_ln["gamma"])
        model.final_ln.bias.copy_(final_ln["beta"])

        head = npz("output_head")
        model.output_head.weight.copy_(head["W"].T)
        model.output_head.bias.copy_(head["b"])

    return model


# --------------------------------------------------------------------------
# The masked-language-model task
# --------------------------------------------------------------------------
def make_batch(sequences, rng, device, mask_fraction=MASK_FRACTION):
    """
    Turn a list of variable-length id arrays into one padded batch.

    Returns:
        ids      (B, N) input, with the hidden positions replaced by [MASK]
        targets  (B, N) the true amino acid at hidden positions, IGNORE_ID elsewhere
        pad_mask (B, N) True where the position is only padding

    15% of each sequence is hidden, at least one position, same as train.py.
    Unlike BERT there is no 80/10/10 split: every chosen position becomes [MASK].
    """
    B = len(sequences)
    N = max(len(s) for s in sequences)

    ids = np.full((B, N), PAD_ID, dtype=np.int64)
    targets = np.full((B, N), IGNORE_ID, dtype=np.int64)

    for row, seq in enumerate(sequences):
        n = len(seq)
        ids[row, :n] = seq
        hidden = rng.choice(n, size=max(1, int(mask_fraction * n)), replace=False)
        targets[row, hidden] = seq[hidden]   # remember the answers before hiding them
        ids[row, hidden] = MASK_ID

    to = lambda a: torch.from_numpy(a).to(device)
    return to(ids), to(targets), to(ids == PAD_ID)


def loss_and_accuracy(logits, targets):
    """Cross-entropy over the hidden positions only, plus how many it got right."""
    loss = F.cross_entropy(
        logits.reshape(-1, logits.shape[-1]), targets.reshape(-1), ignore_index=IGNORE_ID
    )
    asked = targets != IGNORE_ID
    correct = (logits.argmax(-1)[asked] == targets[asked]).float().mean()
    return loss, correct


# --------------------------------------------------------------------------
# Data: identical split to train.py, so the two runs see the same proteins
# --------------------------------------------------------------------------
def load_data(verbose=True):
    """
    Read sequences.txt, drop anything longer than MAX_LEN, then hold out ~8% for
    validation, grouping similar proteins so a protein never has a near-copy on
    the other side of the split.

    Similarity is the Jaccard overlap of 3-letter chunks, > 0.3 counts as similar.
    dataset.py already removed near-copies when building the file; this is the
    second line of defence and, more importantly, reproduces train.py's split
    exactly (same seed, same operations) so the loss numbers are comparable.
    """
    with open(DATA_FILE) as f:
        seqs = [line.strip() for line in f]
    seqs = [np.array([token_to_id.get(a, UNK_ID) for a in s]) for s in seqs if len(s) <= MAX_LEN]

    # one-hot every 3-letter chunk, as a number in base 23
    chunks = np.zeros((len(seqs), 23 ** 3), dtype=np.float32)
    for i, s in enumerate(seqs):
        chunks[i, s[:-2] * 529 + s[1:-1] * 23 + s[2:]] = 1
    shared = chunks @ chunks.T                       # chunks in common, every pair
    size = chunks.sum(axis=1)
    similar = shared / (size[:, None] + size - shared) > 0.3

    # union-find by repeated min: everything in a chain of similar proteins ends
    # up labelled with the smallest index in that chain
    group = np.arange(len(seqs))
    while True:
        new = np.array([group[row].min() for row in similar])
        if (new == group).all():
            break
        group = new

    rng = np.random.default_rng(DATA_SEED)
    val_groups, n_val = [], 0
    for g in rng.permutation(np.unique(group)):
        count = np.sum(group == g)
        if n_val + count <= 0.08 * len(seqs):
            val_groups.append(g)
            n_val += count
    is_val = np.isin(group, val_groups)

    train_seqs = [s for s, v in zip(seqs, is_val) if not v]
    val_seqs = [s for s, v in zip(seqs, is_val) if v]
    if verbose:
        print(f"{len(train_seqs)} training proteins, {len(val_seqs)} validation proteins")
    return train_seqs, val_seqs


# --------------------------------------------------------------------------
# Training
# --------------------------------------------------------------------------
@torch.no_grad()
def evaluate(model, seqs, device, batch_size=BATCH_SIZE):
    """Fixed seed so every evaluation hides the same letters and scores compare."""
    model.eval()
    rng = np.random.default_rng(1)
    total_loss = total_acc = batches = 0
    for start in range(0, len(seqs), batch_size):
        ids, targets, pad_mask = make_batch(seqs[start:start + batch_size], rng, device)
        logits, _ = model(ids, pad_mask)
        loss, acc = loss_and_accuracy(logits, targets)
        total_loss += float(loss); total_acc += float(acc); batches += 1
    model.train()
    return total_loss / batches, total_acc / batches


def train(steps=None, device="cuda", batch_size=BATCH_SIZE, lr=LR, eval_every=EVAL_EVERY):
    device = torch.device(device if device != "cuda" or torch.cuda.is_available() else "cpu")
    print(f"device: {device}")

    train_seqs, val_seqs = load_data()
    rng = np.random.default_rng(DATA_SEED)

    model = ProteinTransformer().to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"{n_params:,} parameters")

    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    if steps is None:
        steps = EPOCHS * len(train_seqs) // batch_size
        print(f"{EPOCHS} epochs = {steps} steps", flush=True)

    best, _ = evaluate(model, val_seqs, device)
    print(f"before training: val loss {best:.3f}", flush=True)

    scores = []
    for step in range(1, steps + 1):
        start = time.perf_counter()
        picks = rng.choice(len(train_seqs), batch_size, replace=False)
        ids, targets, pad_mask = make_batch([train_seqs[i] for i in picks], rng, device)

        logits, _ = model(ids, pad_mask)
        loss, acc = loss_and_accuracy(logits, targets)

        optimizer.zero_grad(set_to_none=True)
        loss.backward()          # the one line model.py spends 200 lines on
        optimizer.step()

        scores.append((float(loss.detach()), float(acc)))
        elapsed = time.perf_counter() - start

        if step % eval_every == 0 or step == steps:
            train_loss, train_acc = np.mean(scores, axis=0)
            val_loss, val_acc = evaluate(model, val_seqs, device)
            print(f"step {step}: train {train_loss:.3f} ({train_acc:.1%}), "
                  f"val {val_loss:.3f} ({val_acc:.1%})", flush=True)
            scores = []
            if val_loss < best:
                best = val_loss
                model.save(OUT_DIR)
        else:
            print(f"step {step}: loss {float(loss.detach()):.3f} ({acc:.1%}) {elapsed:.3f}s", flush=True)

    print(f"done, best val loss {best:.3f}")
    return model


# --------------------------------------------------------------------------
# Parity: does the hand-written version agree with autograd?
# --------------------------------------------------------------------------
def parity(length=40, tolerance=2e-4):
    """
    Load model.py's checkpoint into both models, push one masked sequence
    through each, and compare the forward outputs and every gradient.

    Needs CuPy and a GPU, because model.py does. Everything else here does not.
    """
    import cupy as cp
    import model as scratch
    import train as scratch_train

    assert scratch.alphabet == alphabet, "vocabulary drifted between the two files"
    assert (scratch.PAD_ID, scratch.MASK_ID, scratch.UNK_ID) == (PAD_ID, MASK_ID, UNK_ID)

    rng = np.random.default_rng(0)
    ids = rng.integers(len(special_tokens), VOCAB_SIZE, length)   # real amino acids only
    masked, hidden = scratch_train.mask(ids, rng)

    # --- from scratch (CuPy) ---
    net = scratch.Model(D_MODEL=D_MODEL, N_HEADS=N_HEADS, N_BLOCKS=N_BLOCKS,
                        seq_len=SEQ_LEN, id=SCRATCH_WEIGHTS.name)
    scratch_logits, scratch_attention = net.forward(masked)
    scratch_loss, scratch_acc, grad_logits = scratch_train.loss_and_grad(scratch_logits, ids, hidden)
    net.zero_grad()
    net.backward(grad_logits)

    # --- PyTorch, same weights ---
    model = load_scratch_weights(ProteinTransformer())
    torch_ids = torch.from_numpy(masked).unsqueeze(0)
    targets = torch.full((1, length), IGNORE_ID, dtype=torch.long)
    targets[0, torch.from_numpy(hidden)] = torch.from_numpy(ids[hidden])

    torch_logits, torch_attention = model(torch_ids)
    loss, acc = loss_and_accuracy(torch_logits, targets)
    loss.backward()

    def diff(a, b):
        """Largest absolute disagreement between a CuPy array and a torch tensor."""
        a = np.asarray(cp.asnumpy(a), dtype=np.float64)
        b = b.detach().double().numpy().reshape(a.shape)
        return float(np.abs(a - b).max())

    print(f"sequence length {length}, {len(hidden)} positions hidden")
    print(f"loss      scratch {scratch_loss:.6f}   torch {float(loss.detach()):.6f}")
    print(f"accuracy  scratch {scratch_acc:.4f}      torch {float(acc):.4f}")

    worst = 0.0
    checks = [("logits", diff(scratch_logits, torch_logits[0]))]
    for i, (a, b) in enumerate(zip(scratch_attention, torch_attention)):
        checks.append((f"attention block {i}", diff(a, b[0])))

    # gradients, layer by layer. .T undoes the nn.Linear transpose.
    grads = {l.name: l.grads for l in scratch_train.get_layers(net)}
    pairs = [
        ("embeddings token_table", grads["embeddings"]["token_table"], model.token_table.weight.grad),
        ("embeddings positions", grads["embeddings"]["positional_encoding"], model.positional_encoding.grad),
        ("final_ln gamma", grads["final_ln"]["gamma"], model.final_ln.weight.grad),
        ("final_ln beta", grads["final_ln"]["beta"], model.final_ln.bias.grad),
        ("output_head W", grads["output_head"]["W"], model.output_head.weight.grad.T),
        ("output_head b", grads["output_head"]["b"], model.output_head.bias.grad),
    ]
    for i, block in enumerate(model.blocks):
        g = grads[f"block_{i}_attention"]
        pairs += [
            (f"block {i} ln1 gamma", grads[f"block_{i}_ln1"]["gamma"], block.ln1.weight.grad),
            (f"block {i} ln1 beta", grads[f"block_{i}_ln1"]["beta"], block.ln1.bias.grad),
            (f"block {i} Wq", g["Wq"], block.attention.Wq.weight.grad.T),
            (f"block {i} Wk", g["Wk"], block.attention.Wk.weight.grad.T),
            (f"block {i} Wv", g["Wv"], block.attention.Wv.weight.grad.T),
            (f"block {i} Wo", g["Wo"], block.attention.Wo.weight.grad.T),
            (f"block {i} ln2 gamma", grads[f"block_{i}_ln2"]["gamma"], block.ln2.weight.grad),
            (f"block {i} ln2 beta", grads[f"block_{i}_ln2"]["beta"], block.ln2.bias.grad),
            (f"block {i} ffnn_w1", grads[f"block_{i}_ffnn"]["ffnn_w1"], block.ffnn.fc1.weight.grad.T),
            (f"block {i} ffnn_b1", grads[f"block_{i}_ffnn"]["ffnn_b1"], block.ffnn.fc1.bias.grad),
            (f"block {i} ffnn_w2", grads[f"block_{i}_ffnn"]["ffnn_w2"], block.ffnn.fc2.weight.grad.T),
            (f"block {i} ffnn_b2", grads[f"block_{i}_ffnn"]["ffnn_b2"], block.ffnn.fc2.bias.grad),
        ]
    checks += [(f"grad {name}", diff(a, b)) for name, a, b in pairs]

    print()
    for name, d in checks:
        worst = max(worst, d)
        print(f"  {name:28s} max abs diff {d:.2e}")

    # Batching is the one thing the comparison above cannot catch, because
    # model.py never pads. If the mask is wired correctly, padding a sequence out
    # to a longer batch must not change the answers at its real positions.
    padding_error = padding_check(model, torch_ids)
    worst = max(worst, padding_error)
    print(f"\n  {'padding invariance':28s} max abs diff {padding_error:.2e}")

    print(f"\nworst disagreement: {worst:.2e} (tolerance {tolerance:.0e})")
    print("PASSED" if worst <= tolerance else "FAILED")
    return worst <= tolerance


@torch.no_grad()
def padding_check(model, ids, pad_to=96):
    """
    Run one sequence alone, then again padded out and sitting next to a longer
    one in a batch. The real positions should come out the same either way.
    """
    alone, _ = model(ids)

    length = ids.shape[1]
    filler = torch.randint(len(special_tokens), VOCAB_SIZE, (1, pad_to))
    padded = torch.full((1, pad_to), PAD_ID, dtype=torch.long)
    padded[0, :length] = ids[0]
    batch = torch.cat([padded, filler], dim=0)

    batched, _ = model(batch, batch.eq(PAD_ID))
    return float((batched[0, :length] - alone[0]).abs().max())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    p_train = sub.add_parser("train", help="train the model")
    p_train.add_argument("--steps", type=int, default=None, help="default: 22 epochs")
    p_train.add_argument("--device", default="cuda")
    p_train.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    p_train.add_argument("--lr", type=float, default=LR)
    p_train.add_argument("--eval-every", type=int, default=EVAL_EVERY)

    p_parity = sub.add_parser("parity", help="compare against the from-scratch model")
    p_parity.add_argument("--length", type=int, default=40)

    args = parser.parse_args()
    if args.command == "train":
        train(args.steps, args.device, args.batch_size, args.lr, args.eval_every)
    else:
        raise SystemExit(0 if parity(args.length) else 1)


if __name__ == "__main__":
    main()
