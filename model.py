"""
Now that we understand the attention mechanism and how the whole loop is going to be structured,
We can write the code in a proper modular manner so it handles its own weights gracefully.
the plan is to have one main Model class that will be the parent of all the components.
but the parent will be responsible for loading the weights and passing them to the children.
"""


import uuid
import numpy as np
from pathlib import Path
import json

FILE_PATH = Path("weights")
SEED = 36
PAD_ID = token_to_id['[PAD]']
class Model:
    def __init__(self, D_MODEL, N_HEADS, N_BLOCKS, seq_len, seed, id = None):
        self.D_MODEL = D_MODEL
        self.DFF = 4 * self.D_MODEL
        self.VOCAB_SIZE = 23
        if (D_MODEL % N_HEADS != 0):
            raise ValueError("The dimensions of each token id not divisible by the number of heads")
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
                raise ValueError(
                    f"Settings don't match the saved model '{self.id}'.\n"
                    f"Saved:   {saved}\n"
                    f"Current: {current}"
                )
        else:
            with open(config_path, "w") as f:
                json.dump(current, f, indent=4)

def load_or_create_file(file_path, spec, rng):
    file_path = Path(file_path)

    if file_path.exists():
        data = np.load(file_path)
        params = {}
        for name, (shape, _) in spec.items():
            if name not in data:
                raise ValueError(f"{file_path.name}: missing weight '{name}'")
            if data[name].shape != shape:
                raise ValueError(
                    f"{file_path.name}: '{name}' has shape {data[name].shape}, expected {shape}"
                )
            params[name] = data[name]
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
            raise ValueError(f"Unknown init type '{init}' for weight '{name}'")

    file_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(file_path, **params)
    return params
class Layer:
    def __init__(self, name, folder, rng, weights_list):
        self.name = name
        self.folder = folder
        self.rng = rng
        self.weights_list = weights_list
        self.path = Path(folder) / f"{name}.npz"
        self.params = load_or_create_file(self.path, weights_list, rng)
        self.grads = {name: np.zeros_like(value) for name, value in self.params.items()}
        self.cache = {}
    
    def save(self):
        np.savez(self.path, **self.params)

    def zero_grad(self):
        for name in self.grads:
            self.grads[name].fill(0)

    def forward(self, x):
        raise NotImplementedError(f"{type(self).__name__} must implement forward()")

    def backward(self, grad):
        raise NotImplementedError(f"{type(self).__name__} must implement backward()")

def softmax(x):
    max_ = np.max(x, axis=-1, keepdims=True)
    exp = np.exp(x - max_)
    return exp / np.sum(exp, axis=-1, keepdims=True)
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
        seq_len = x.shape[0]
        
        Q = Q.reshape(seq_len, self.N_HEADS, self.HEAD_DIM).transpose(1, 0, 2)
        K = K.reshape(seq_len, self.N_HEADS, self.HEAD_DIM).transpose(1, 0, 2)
        V = V.reshape(seq_len, self.N_HEADS, self.HEAD_DIM).transpose(1, 0, 2)
        
        multi_head_attention = Q @ K.transpose(0, 2, 1) / np.sqrt(self.HEAD_DIM)
        pad_mask = (ids == PAD_ID)
        multi_head_attention[..., pad_mask] = -1e9
        attention_weights = softmax(multi_head_attention)
        attention_output = attention_weights @ V
        attention_output = attention_output.transpose(1, 0, 2).reshape(seq_len, self.D_MODEL)
        attention_output = attention_output @ Wo
        return attention_output, attention_weights