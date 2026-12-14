"""
Gives ESM-2 the same test as our model: same validation proteins, same hidden letters.
Needs: pip install torch transformers
"""
import sys
from pathlib import Path

import numpy as np
import torch
from transformers import AutoTokenizer, EsmForMaskedLM

sys.path.insert(0, str(Path(__file__).parent.parent))
from model import alphabet
from train import load_data, mask

_, val_seqs = load_data()

for name in ["facebook/esm2_t6_8M_UR50D", "facebook/esm2_t12_35M_UR50D"]:
    tokenizer = AutoTokenizer.from_pretrained(name)
    esm = EsmForMaskedLM.from_pretrained(name).eval()
    # our token id -> ESM-2 token id
    to_esm = np.array([tokenizer.convert_tokens_to_ids("X" if a.startswith("[") else a) for a in alphabet])

    rng = np.random.default_rng(1)  # same seed as evaluate() in train.py, so the same letters are hidden
    scores = []
    for ids in val_seqs:
        _, hidden = mask(ids, rng)
        tokens = to_esm[ids]
        answers = torch.tensor(tokens[hidden])
        tokens[hidden] = tokenizer.mask_token_id
        tokens = torch.tensor([[tokenizer.cls_token_id, *tokens, tokenizer.eos_token_id]])
        with torch.no_grad():
            logits = esm(input_ids=tokens).logits[0, 1:-1][torch.tensor(hidden)]
        loss = torch.nn.functional.cross_entropy(logits, answers).item()
        accuracy = (logits.argmax(dim=1) == answers).float().mean().item()
        scores.append((loss, accuracy))
    loss, accuracy = np.mean(scores, axis=0)
    print(f"{name}: loss {loss:.3f}, accuracy {accuracy:.1%}", flush=True)
