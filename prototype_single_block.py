import numpy as np
from pathlib import Path

# There are 20 amino acids that make up proteins.
# In a protein sequence, each amino acid is represented by a single letter code.
# Our goal is to use the attention mechanism to predict missing amino acids
# in a protein sequence based on the surrounding context.

# OK SO THE BELLOW IS THE IMPLEMENTATION OF A SINGLE BLOCK OF A TRANSFORMER MODEL 
# MADE ENTIRELY FROM SCRATCH USING NUMPY. IT INCLUDES THE EMBEDDING LAYER, ATTENTION MECHANISM, FEEDFORWARD NEURAL NETWORK, AND LAYER NORMALIZATION.
# THIS IS JUST THE FORWARD PASS, NEXT STEP IS TO IMPLEMENT FILE MANAGEMENT AND STACKING MULTIPLE BLOCKS TO CREATE A FULL TRANSFORMER MODEL.
# THEN THE BACK PASS AND TRAINING LOOP WILL BE IMPLEMENTED.
# STILL A LOT OF WORK TO DO, BUT THIS IS A GOOD START.

"""
A quick note by doing this from scratch really gives me a indeapth understanding of how transformers work.
Reading the paper and implementing really shows me how a few simple matrix operations chained create models 
such as ChatGPT.
"""

rng = np.random.default_rng(seed=42)
amino_acids = ['A', 'R', 'N', 'D', 'C', 'Q', 'E', 'G', 'H', 'I',
               'L', 'K', 'M', 'F', 'P', 'S', 'T', 'W', 'Y', 'V']

# Special tokens:
# [PAD]  - filler so all sequences in a batch have the same length (index 0)
# [MASK] - marks a position the model must predict
# [UNK]  - any letter not in the 20 standard amino acids (X, B, Z, J, U, O)

special_tokens = ['[PAD]', '[MASK]', '[UNK]']

alphabet = special_tokens + amino_acids

token_to_id = {token: i for i, token in enumerate(alphabet)}
id_to_token = {i: token for i, token in enumerate(alphabet)}

PAD_ID = token_to_id['[PAD]']
MASK_ID = token_to_id['[MASK]']
UNK_ID = token_to_id['[UNK]']
VOCAB_SIZE = len(alphabet)

MAX_LEN = 512

def encode(sequence, max_len=MAX_LEN):
    """
    convert a protein sequence into a numpy array of token IDs, padding or truncating to max_len
    """
    sequence = sequence.upper().strip()
    if len(sequence) > max_len:
        start = rng.integers(0, len(sequence) - max_len + 1)
        sequence = sequence[start:start + max_len]
    ids = np.full(max_len, PAD_ID, dtype=np.int64)

    for i, letter in enumerate(sequence):
        ids[i] = token_to_id.get(letter, UNK_ID)

    return ids

D_MODEL = 64
EMBED_FILE_PATH = Path("Transformer/embedding_table.npy")

if EMBED_FILE_PATH.exists():
    embedding_table = np.load(EMBED_FILE_PATH)
else:
    embedding_table = rng.normal(0.0, 0.02,size=(VOCAB_SIZE, D_MODEL))
    np.save(EMBED_FILE_PATH, embedding_table)

def embed(ids):
    """
    Convert a numpy array of token IDs into a numpy array of embeddings.
    """
    return embedding_table[ids] + positional_encoding

POSITIONAL_ENCODING_FILE_PATH = Path("Transformer/positional_encoding.npy")

if POSITIONAL_ENCODING_FILE_PATH.exists():
    positional_encoding = np.load(POSITIONAL_ENCODING_FILE_PATH)
else:
    positional_encoding = rng.normal(0.0, 0.02, size=(MAX_LEN, D_MODEL))
    np.save(POSITIONAL_ENCODING_FILE_PATH, positional_encoding)


N_HEADS = 4
HEAD_DIM = D_MODEL // N_HEADS

def load_or_create(path, shape):
    """Load a weight matrix from disk, or create it randomly and save it."""
    path = Path(path)
    if path.exists():
        return np.load(path)
    weights = rng.normal(0.0, 0.02, size=shape)
    np.save(path, weights)
    return weights


Wq = load_or_create("Transformer/Wq.npy", (D_MODEL, D_MODEL))
Wk = load_or_create("Transformer/Wk.npy", (D_MODEL, D_MODEL))
Wv = load_or_create("Transformer/Wv.npy", (D_MODEL, D_MODEL))
Wo = load_or_create("Transformer/Wo.npy", (D_MODEL, D_MODEL))

def softmax(x):
    max_ = np.max(x, axis=-1, keepdims=True)
    exp = np.exp(x - max_)
    return exp / np.sum(exp, axis=-1, keepdims=True)

def attention(x, Ids):
    seq_len = x.shape[0]
    Q = x @ Wq
    K = x @ Wk
    V = x @ Wv
    Q = Q.reshape(seq_len, N_HEADS, HEAD_DIM).transpose(1, 0, 2)
    K = K.reshape(seq_len, N_HEADS, HEAD_DIM).transpose(1, 0, 2)
    V = V.reshape(seq_len, N_HEADS, HEAD_DIM).transpose(1, 0, 2)

    multi_head_attention = Q @ K.transpose(0, 2, 1) / np.sqrt(HEAD_DIM)
    # MASKING ALL [PAD] TOKENS
    # Block [PAD] columns so no slot takes information from padding.
    pad_mask = (Ids == PAD_ID)
    multi_head_attention[..., pad_mask] = -1e9
    attention_weights = softmax(multi_head_attention)
    # We now have a matrix which contains the attention weights
    # This tells us how much each token is affected by every other token in the sequence.
    # Now we multiply the attention weights by the values to get the output of the attention mechanism.
    attention_output = attention_weights @ V
    attention_output = attention_output.transpose(1, 0, 2).reshape(seq_len, D_MODEL)
    attention_output = attention_output @ Wo
    return attention_output, attention_weights

# Initialize gamma and beta for layer normalization to 1 and 0
if Path("Transformer/gamma.npy").exists():
    gamma = np.load("Transformer/gamma.npy")
else:
    gamma = np.ones((D_MODEL,))
    np.save("Transformer/gamma.npy", gamma)

if Path("Transformer/beta.npy").exists():
    beta = np.load("Transformer/beta.npy")
else:
    beta = np.zeros((D_MODEL,))
    np.save("Transformer/beta.npy", beta)
    
# Load FFNN weights only 2 layers for simplicity, shape (D_MODEL, D_MODEL * 4)
if Path("Transformer/ffnn_w1.npy").exists():
    ffnn_w1 = np.load("Transformer/ffnn_w1.npy")
else:
    ffnn_w1 = rng.normal(0.0, 0.02, size=(D_MODEL, D_MODEL * 4))
    np.save("Transformer/ffnn_w1.npy", ffnn_w1)

if Path("Transformer/ffnn_w2.npy").exists():
    ffnn_w2 = np.load("Transformer/ffnn_w2.npy")
else:
    ffnn_w2 = rng.normal(0.0, 0.02, size=(D_MODEL * 4, D_MODEL))
    np.save("Transformer/ffnn_w2.npy", ffnn_w2)

# Load B1 and B2 for the FFNN, shape (D_MODEL * 4,) and (D_MODEL,)
if Path("Transformer/ffnn_b1.npy").exists():
    ffnn_b1 = np.load("Transformer/ffnn_b1.npy")
else:
    ffnn_b1 = np.zeros((D_MODEL * 4,))
    np.save("Transformer/ffnn_b1.npy", ffnn_b1)

if Path("Transformer/ffnn_b2.npy").exists():
    ffnn_b2 = np.load("Transformer/ffnn_b2.npy")
else:
    ffnn_b2 = np.zeros((D_MODEL,))
    np.save("Transformer/ffnn_b2.npy", ffnn_b2)

def gelu(x):
    return  0.5 * x * (1 + np.tanh(0.7979 * (x + 0.044715 * x**3)))

def ffnn(x):
    # A simple feedforward neural network with one hidden layer
    hidden = gelu(x @ ffnn_w1 + ffnn_b1)
    output = hidden @ ffnn_w2 + ffnn_b2
    return output


def normalize(x):
    mean = np.mean(x, axis=-1, keepdims=True)
    std = np.std(x, axis=-1, keepdims=True)
    return gamma * (x - mean) / (std + 1e-6) + beta

# a full forward pass through the model, including attention and a feedforward layer
def forward_pass(Ids):
    x = embed(Ids)
    attention_output, attention_weights = attention(normalize(x), Ids)
    # Add and Norm (Pre Norm)
    x = x + attention_output
    ffnn_output = ffnn(normalize(x))
    x = x + ffnn_output
    normalized_output = normalize(x)
    return normalized_output, attention_weights