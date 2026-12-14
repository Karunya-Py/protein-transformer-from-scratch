import json
import math
import uuid
import cupy as cp
import numpy as np
from pathlib import Path

FILE_PATH = Path(__file__).parent / "weights"
SEED = 36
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
MAX_LEN = 512


def encode(sequence, rng, max_len=MAX_LEN):
    sequence = sequence.upper().strip()
    if len(sequence) > max_len:
        start = rng.integers(0, len(sequence) - max_len + 1)
        sequence = sequence[start:start + max_len]
    ids = np.full(max_len, PAD_ID, dtype=np.int64)
    for i, letter in enumerate(sequence):
        ids[i] = token_to_id.get(letter, UNK_ID)
    return ids

def softmax(x):
    max_ = cp.max(x, axis=-1, keepdims=True)
    exp = cp.exp(x - max_)
    return exp / cp.sum(exp, axis=-1, keepdims=True)

def residual_backward(grad_out):
    return grad_out, grad_out

def gelu(x):
    return 0.5 * x * (1 + cp.tanh(0.7979 * (x + 0.044715 * x * x * x)))

def gelu_backward(z, grad_out):
    c = 0.7979
    k = 0.044715
    u = c * (z + k * z * z * z)
    th = cp.tanh(u)
    d_gelu = 0.5 * (1.0 + th) + 0.5 * z * (1.0 - th * th) * c * (1.0 + 3.0 * k * z * z)
    return grad_out * d_gelu


class Layer:
    def __init__(self, name, folder, rng, weights_list):
        self.name = name
        self.folder = folder
        self.rng = rng
        self.weights_list = weights_list
        self.path = Path(folder) / f"{name}.npz"
        self.params = load_or_create_file(self.path, weights_list, rng)
        self.grads = {name: cp.zeros_like(val) for name, val in self.params.items()}
        self.cache = {}

    def save(self):
        np.savez(self.path, **{name: cp.asnumpy(p) for name, p in self.params.items()})

    def zero_grad(self):
        for k_name in self.grads:
            self.grads[k_name].fill(0)

    def forward(self, x):
        raise NotImplementedError("do it")

    def backward(self, grad):
        raise NotImplementedError("do it")


def load_or_create_file(file_path, spec, rng):
    file_path = Path(file_path)

    if file_path.exists():
        with np.load(file_path) as data:
            params = {}
            for name, (shape, _) in spec.items():
                if name not in data:
                    raise ValueError(f"{file_path.name}: missing weight '{name}'")
                if data[name].shape != shape:
                    raise ValueError(
                        f"{file_path.name}: '{name}' shape mismatch"
                    )
                params[name] = cp.asarray(data[name])
        return params

    params = {}
    for name, (shape, init) in spec.items():
        if init == "random":
            params[name] = rng.normal(0.0, 0.02, size=shape).astype(np.float32)
        elif init == "ones":
            params[name] = np.ones(shape, dtype=np.float32)
        elif init == "zeros":
            params[name] = np.zeros(shape, dtype=np.float32)
        else:
            raise ValueError(f"bad init {init}")

    file_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(file_path, **params)
    return {name: cp.asarray(p) for name, p in params.items()}


class Model:
    def __init__(self, D_MODEL, N_HEADS, N_BLOCKS, seq_len, seed=SEED, id=None):
        self.D_MODEL = D_MODEL
        self.DFF = 4 * self.D_MODEL
        self.VOCAB_SIZE = VOCAB_SIZE
        if D_MODEL % N_HEADS != 0:
            raise ValueError("dim not div by heads")
        self.D_HEAD = D_MODEL // N_HEADS
        self.N_HEADS = N_HEADS
        self.N_BLOCKS = N_BLOCKS
        self.seq_len = seq_len
        self.id = id if id is not None else str(uuid.uuid4())
        self.seed = seed
        self.rng = np.random.default_rng(seed)
        self.path = Path(FILE_PATH) / f"{self.id}"
        self.path.mkdir(parents=True, exist_ok=True)
        self.save_config()

        self.embeddings = Embedings(
            "embeddings", self.path, self.rng, self.VOCAB_SIZE, self.D_MODEL, self.seq_len
        )
        self.blocks = [
            Block(f"block_{i}", self.path, self.rng, self.D_MODEL, self.N_HEADS, self.DFF)
            for i in range(self.N_BLOCKS)
        ]
        self.final_ln = Normalize("final_ln", self.path, self.rng, self.D_MODEL)
        self.output_head = OutputHead(
            "output_head", self.path, self.rng, self.D_MODEL, self.VOCAB_SIZE
        )
        self.components = [self.embeddings, *self.blocks, self.final_ln, self.output_head]

    def forward(self, ids):
        ids = cp.asarray(ids)
        x = self.embeddings.forward(ids)
        attention_maps = []
        for block in self.blocks:
            x, attention_weights = block.forward(x, ids)
            attention_maps.append(attention_weights)
        x = self.final_ln.forward(x)
        logits = self.output_head.forward(x)
        return logits, attention_maps

    def backward(self, grad_logits):
        grad = self.output_head.backward(grad_logits)
        grad = self.final_ln.backward(grad)
        for block in reversed(self.blocks):
            grad = block.backward(grad)
        self.embeddings.backward(grad)

    def save(self):
        for component in self.components:
            component.save()

    def zero_grad(self):
        for component in self.components:
            component.zero_grad()

    def config(self):
        return {
            "id": self.id,
            "D_MODEL": self.D_MODEL,
            "N_HEADS": self.N_HEADS,
            "D_HEAD": self.D_HEAD,
            "DFF": self.DFF,
            "N_BLOCKS": self.N_BLOCKS,
            "VOCAB_SIZE": self.VOCAB_SIZE,
            "seq_len": self.seq_len,
            "seed": self.seed,
        }

    def save_config(self):
        config_path = self.path / "config.json"
        current = self.config()

        if config_path.exists():
            with open(config_path) as f:
                saved = json.load(f)
            if saved != current:
                raise ValueError("config mismatch!!")
        else:
            with open(config_path, "w") as f:
                json.dump(current, f, indent=4)


class Attention(Layer):
    def __init__(self, name, folder, rng, D_MODEL, N_HEADS):
        self.HEAD_DIM = D_MODEL // N_HEADS
        self.D_MODEL = D_MODEL
        self.N_HEADS = N_HEADS
        self.weights_list = {
            "Wq": ((D_MODEL, D_MODEL), "random"),
            "Wk": ((D_MODEL, D_MODEL), "random"),
            "Wv": ((D_MODEL, D_MODEL), "random"),
            "Wo": ((D_MODEL, D_MODEL), "random"),
        }
        super().__init__(name, folder, rng, self.weights_list)

    def forward(self, x, ids):
        Wq = self.params["Wq"]
        Wk = self.params["Wk"]
        Wv = self.params["Wv"]
        Wo = self.params["Wo"]

        Q = x @ Wq
        K = x @ Wk
        V = x @ Wv
        N = x.shape[0]

        Q_h = Q.reshape(N, self.N_HEADS, self.HEAD_DIM).transpose(1, 0, 2)
        K_h = K.reshape(N, self.N_HEADS, self.HEAD_DIM).transpose(1, 0, 2)
        V_h = V.reshape(N, self.N_HEADS, self.HEAD_DIM).transpose(1, 0, 2)

        S = (Q_h @ K_h.transpose(0, 2, 1)) / math.sqrt(self.HEAD_DIM)
        pad_mask = (ids == PAD_ID)
        S = cp.where(pad_mask, -1e9, S)
        A = softmax(S)
        O_h = A @ V_h
        O = O_h.transpose(1, 0, 2).reshape(N, self.D_MODEL)
        Y = O @ Wo

        self.cache["x"] = x
        self.cache["Q_h"] = Q_h
        self.cache["K_h"] = K_h
        self.cache["V_h"] = V_h
        self.cache["A"] = A
        self.cache["O"] = O

        return Y, A

    def backward(self, grad_out):
        x = self.cache["x"]
        Q_h = self.cache["Q_h"]
        K_h = self.cache["K_h"]
        V_h = self.cache["V_h"]
        A = self.cache["A"]
        O = self.cache["O"]
        N = x.shape[0]

        self.grads["Wo"] += O.T @ grad_out
        dO = grad_out @ self.params["Wo"].T

        G = dO.reshape(N, self.N_HEADS, self.HEAD_DIM).transpose(1, 0, 2)

        dV_h = cp.matmul(A.transpose(0, 2, 1), G)
        dA = cp.matmul(G, V_h.transpose(0, 2, 1))

        sum_gA = cp.sum(dA * A, axis=-1, keepdims=True)
        dS = A * (dA - sum_gA)

        inv_sqrt_d = 1.0 / math.sqrt(self.HEAD_DIM)
        dQ_h = inv_sqrt_d * cp.matmul(dS, K_h)
        dK_h = inv_sqrt_d * cp.matmul(dS.transpose(0, 2, 1), Q_h)

        dQ = dQ_h.transpose(1, 0, 2).reshape(N, self.D_MODEL)
        dK = dK_h.transpose(1, 0, 2).reshape(N, self.D_MODEL)
        dV = dV_h.transpose(1, 0, 2).reshape(N, self.D_MODEL)

        self.grads["Wq"] += x.T @ dQ
        self.grads["Wk"] += x.T @ dK
        self.grads["Wv"] += x.T @ dV

        grad_x = (
            dQ @ self.params["Wq"].T
            + dK @ self.params["Wk"].T
            + dV @ self.params["Wv"].T
        )
        return grad_x


class FeedForward(Layer):
    def __init__(self, name, folder, rng, DFF, D_MODEL):
        self.weights_list = {
            "ffnn_w1": ((D_MODEL, DFF), "random"),
            "ffnn_b1": ((DFF,), "zeros"),
            "ffnn_w2": ((DFF, D_MODEL), "random"),
            "ffnn_b2": ((D_MODEL,), "zeros"),
        }
        super().__init__(name, folder, rng, self.weights_list)
        self.DFF = DFF

    def forward(self, x):
        ffnn_w1 = self.params["ffnn_w1"]
        ffnn_b1 = self.params["ffnn_b1"]
        ffnn_w2 = self.params["ffnn_w2"]
        ffnn_b2 = self.params["ffnn_b2"]

        z1 = x @ ffnn_w1 + ffnn_b1
        hidden = gelu(z1)
        output = hidden @ ffnn_w2 + ffnn_b2

        self.cache["x"] = x
        self.cache["z1"] = z1
        self.cache["hidden"] = hidden
        return output

    def backward(self, grad_out):
        x = self.cache["x"]
        z1 = self.cache["z1"]
        hidden = self.cache["hidden"]

        self.grads["ffnn_w2"] += hidden.T @ grad_out
        self.grads["ffnn_b2"] += cp.sum(grad_out, axis=0)
        d_hidden = grad_out @ self.params["ffnn_w2"].T

        d_z1 = gelu_backward(z1, d_hidden)

        self.grads["ffnn_w1"] += x.T @ d_z1
        self.grads["ffnn_b1"] += cp.sum(d_z1, axis=0)
        grad_x = d_z1 @ self.params["ffnn_w1"].T

        return grad_x


class Normalize(Layer):
    def __init__(self, name, folder, rng, D_MODEL):
        self.weights_list = {
            "gamma": ((D_MODEL,), "ones"),
            "beta": ((D_MODEL,), "zeros")
        }
        super().__init__(name, folder, rng, self.weights_list)

    def forward(self, x):
        mean = cp.mean(x, axis=-1, keepdims=True)
        var = cp.var(x, axis=-1, keepdims=True)
        std = cp.sqrt(var + 1e-5)
        x_norm = (x - mean) / std
        self.cache["x_norm"] = x_norm
        self.cache["std"] = std
        return self.params["gamma"] * x_norm + self.params["beta"]

    def backward(self, grad_out):
        x_norm = self.cache["x_norm"]
        std = self.cache["std"]
        gamma = self.params["gamma"]

        reduce_axes = tuple(range(grad_out.ndim - 1))
        self.grads["gamma"] += cp.sum(grad_out * x_norm, axis=reduce_axes)
        self.grads["beta"] += cp.sum(grad_out, axis=reduce_axes)

        dx_norm = grad_out * gamma
        mean_dx = cp.mean(dx_norm, axis=-1, keepdims=True)
        mean_dx_xnorm = cp.mean(dx_norm * x_norm, axis=-1, keepdims=True)
        grad_x = (dx_norm - mean_dx - x_norm * mean_dx_xnorm) / std
        return grad_x


class Embedings(Layer):
    def __init__(self, name, folder, rng, VOCAB_SIZE, D_MODEL, SEQ_LEN):
        self.weights_list = {
            "token_table": ((VOCAB_SIZE, D_MODEL), "random"),
            "positional_encoding": ((SEQ_LEN, D_MODEL), "random")
        }
        super().__init__(name, folder, rng, self.weights_list)

    def forward(self, ids):
        token_table = self.params["token_table"]
        positional_encoding = self.params["positional_encoding"]
        self.cache["ids"] = ids
        return token_table[ids] + positional_encoding[:len(ids)]

    def backward(self, grad_out):
        ids = self.cache["ids"]
        seq_len = len(ids)

        cp.add.at(self.grads["token_table"], ids, grad_out)
        self.grads["positional_encoding"][:seq_len] += grad_out


class Block:
    def __init__(self, name, folder, rng, D_MODEL, N_HEADS, DFF):
        self.name = name
        self.ln1 = Normalize(f"{name}_ln1", folder, rng, D_MODEL)
        self.attention = Attention(f"{name}_attention", folder, rng, D_MODEL, N_HEADS)
        self.ln2 = Normalize(f"{name}_ln2", folder, rng, D_MODEL)
        self.ffnn = FeedForward(f"{name}_ffnn", folder, rng, DFF, D_MODEL)
        self.layers = [self.ln1, self.attention, self.ln2, self.ffnn]

    def forward(self, x, ids):
        attention_output, attention_weights = self.attention.forward(self.ln1.forward(x), ids)
        x = x + attention_output
        x = x + self.ffnn.forward(self.ln2.forward(x))
        return x, attention_weights

    def backward(self, grad_out):
        grad_x_mid, grad_ffnn_out = residual_backward(grad_out)
        grad_ln2_out = self.ffnn.backward(grad_ffnn_out)
        grad_x_mid_from_ln2 = self.ln2.backward(grad_ln2_out)
        grad_x_mid = grad_x_mid + grad_x_mid_from_ln2

        grad_x_in, grad_attn_out = residual_backward(grad_x_mid)
        grad_ln1_out = self.attention.backward(grad_attn_out)
        grad_x_in_from_ln1 = self.ln1.backward(grad_ln1_out)
        grad_x_in = grad_x_in + grad_x_in_from_ln1

        return grad_x_in

    def save(self):
        for l in self.layers:
            l.save()

    def zero_grad(self):
        for l in self.layers:
            l.zero_grad()


class OutputHead(Layer):
    def __init__(self, name, folder, rng, D_MODEL, VOCAB_SIZE):
        self.weights_list = {
            "W": ((D_MODEL, VOCAB_SIZE), "random"),
            "b": ((VOCAB_SIZE,), "zeros"),
        }
        super().__init__(name, folder, rng, self.weights_list)

    def forward(self, x):
        self.cache["x"] = x
        return x @ self.params["W"] + self.params["b"]

    def backward(self, grad_out):
        x = self.cache["x"]
        self.grads["W"] += x.T @ grad_out
        self.grads["b"] += cp.sum(grad_out, axis=0)
        return grad_out @ self.params["W"].T