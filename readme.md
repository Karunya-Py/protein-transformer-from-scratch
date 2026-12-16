# Protein Transformer from Scratch

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-from%20scratch-013243?logo=numpy&logoColor=white)
![PyTorch](https://img.shields.io/badge/verified%20against-PyTorch-EE4C2C?logo=pytorch&logoColor=white)
![Status](https://img.shields.io/badge/status-v1%20done%2C%20parked%20here-blue)

**What this is: a transformer encoder written from scratch, no ML libraries, that reads a protein sequence with letters hidden and predicts what the missing amino acids are.** Every forward and backward pass derived and written by hand. It trains, it learns, and it is verified correct against a PyTorch build of the same architecture.

I started this to properly understand attention by building every piece myself, and that part is done. It was also built around a research question, whether the attention maps recover real 3D contacts, and that is where I'm stopping. See [Where this stops](#where-this-stops).

---

## Contents

- [Some background on proteins](#some-background-on-proteins)
- [What I built](#what-i-built)
- [The research question](#the-research-question)
- [How the model works](#how-the-model-works)
- [Done so far](#done-so-far)
- [Results](#results)
- [Where this stops](#where-this-stops)
- [References](#references)
- [Videos that helped me](#videos-that-helped-me)

---

## Some background on proteins

Ok so this whole project is about protein chains. We know the sequence of millions of proteins, but we don't know what most of them actually look like in 3D.

The fascinating part is that in biology, a protein's shape largely decides its function. Figure out the shape and you get a big clue about what the protein does.

Proteins are made of **amino acids** held together by **peptide bonds**. In proper terms, amino acids are the monomers, and a protein is made of one or more **polypeptide chains** of those monomers.

The recipe for each protein is a **gene**, stored in DNA. The building factory is the **ribosome**, which reads the recipe and puts the amino acids together in order. This is **protein synthesis**.

The amazing thing is that a single change in the recipe can have huge effects. In the **HBB** gene, one DNA letter changing from A to T turns the codon `GAG` into `GTG`. That swaps one amino acid in haemoglobin, **glutamate → valine**. Now, when oxygen is low, the haemoglobin molecules stick together into long fibres and bend the red blood cell into a sickle shape. That one swap causes **sickle cell disease**.

<p align="center">
  <img src="images/sickle-cell.png" alt="A single-letter mutation in the HBB gene changes glutamate to valine, causing haemoglobin to clump and red blood cells to sickle" width="600">
  <br>
  <sub>Image: Ramadas &amp; Sparkenbaugh (2023), <a href="https://doi.org/10.3389/fmed.2023.1141020"><em>Front. Med.</em> 10:1141020</a>, Figure 1. <a href="https://creativecommons.org/licenses/by/4.0/">CC BY 4.0</a>.</sub>
</p>

### What an amino acid is

Each amino acid has a central carbon attached to four things:
- an **amino group**
- a **carboxyl group**
- a hydrogen
- an **R group** (side chain)

The R group is the only part that differs between the 20 amino acids, and it's what gives each one its personality.

### How the shape happens

Protein structure is usually described in four levels:

| Level | What it is |
|---|---|
| **Primary** | The sequence of amino acids |
| **Secondary** | Small local patterns, mainly alpha helices and beta pleated sheets |
| **Tertiary** | The full 3D fold of one chain |
| **Quaternary** | Several chains fitting together (like haemoglobin, which has four) |

Secondary structures are held in place by **hydrogen bonds** between the backbone's C=O and N–H groups. In the picture below, those are the dashed yellow lines. A single protein usually has many helices and sheets, connected by loops.

<p align="center">
  <img src="images/protein-shape.png" alt="Alpha helix and beta pleated sheet, with hydrogen bonds shown as dashed lines" width="420">
</p>
<!-- TODO: add image credit -->

The main driver of the final fold is the R groups. Some are **hydrophilic** (like water) and some are **hydrophobic** (avoid water). The water-loving ones usually end up on the outside of the fold and the water-avoiding ones get buried inside.

That's only one effect. Hydrogen bonds, charge attractions, disulfide bridges and **van der Waals** forces all play a part too.

This is just a basic introduction to the world of protein folding.

### How structures are found today

The classic method is **X-ray crystallography**. The first protein structure ever solved this way was **myoglobin**. Two other main methods today are **cryo-electron microscopy (cryo-EM)** and **NMR**.

<p align="center">
  <img src="images/myoglobin.png" alt="Ribbon model of myoglobin, mostly alpha helices wrapped around a heme group" width="360">
  <br>
  <sub>Image: sperm whale myoglobin, <a href="https://www.rcsb.org/structure/2MGM">PDB 2MGM</a> (Quillin et al., 1993), from the RCSB PDB.</sub>
</p>

All of these are slow and expensive, which is why predicting structure from sequence is such a big deal. The current best models include **AlphaFold** (Google DeepMind) and **ESMFold** (Meta's ESM team).

### The Ras superfamily and PF00071

I'm training on the **Ras superfamily** (named after "Rat sarcoma virus"), a group of monomeric G proteins that act as molecular switches inside cells. They help control cell growth, cell division, and communication between cells.

The superfamily splits into five main families: Ras, Rho, Ran, Rab, and Arf GTPases. The Ras family itself divides into six subfamilies (Ras, Ral, Rap, Rheb, Rad, and Rit), with Miro as a newer member. Every subfamily shares a core G domain of roughly 160 to 200 amino acids that binds and hydrolyses GTP.

When a Ras protein binds **GTP**, it turns **ON** and signals downstream proteins. When GTP is hydrolysed to **GDP** and a phosphate group (`PO4^2-`) is released, Ras turns **OFF** and stops signalling.

<p align="center">
  <img src="images/RAS.png" alt="Ras molecular switch cycle between OFF (GDP-bound, assisted by GAP) and ON (GTP-bound, assisted by GEF)" width="460">
</p>

<p align="center">
  <img src="images/image.png" alt="3D ribbon model of a small GTPase G domain bound to a guanine nucleotide and magnesium ion" width="380">
</p>

**Pfam** groups protein regions into families by sequence similarity and shared structural or functional traits. My first dataset used Pfam family **`PF00071`**. `PF00071` is not a single gene, protein, or organism: it labels the conserved small GTPase domain shared across several subfamilies:

| Subfamily | Main role |
|---|---|
| Ras | Cell growth and signalling |
| Rab | Vesicle transport and intracellular trafficking |
| Rac | Cytoskeleton regulation and cell movement |
| Ral | Cell signalling and membrane trafficking |
| Ran | Transport between the nucleus and cytoplasm |
| Rap | Cell adhesion and signalling |
| Ypt1 | Vesicle trafficking, especially in yeast |

---

## What I built

1. **A transformer encoder from scratch in NumPy:** embeddings, attention, layer norm, feed-forward, and the full backward pass. No ML libraries, so I properly understand every operation. ✅
2. **Trained as a masked language model:** hide some amino acids in a sequence and make the model guess them from the surrounding context. ✅
3. **Verified against PyTorch:** same weights, same input, outputs and gradients match to `3.8e-06`. ✅
4. **Scaled up with PyTorch** once the from-scratch version was proven correct. ✅
5. **Benchmarked against ESM-2** (8M and 35M), Meta's protein language model. ✅
6. **Read 3D contacts out of the attention maps.** Not done. This is [where I'm stopping](#where-this-stops).

Items 1 to 5 are v1, and that is what this repo is. Item 6 was the original motivation, and it turned out to need a lot more research than the model itself did.

The original transformer from *Attention Is All You Need* was built for translation, so it has two halves. I only built the **left half, the encoder**, because I don't need to generate text, just understand the sequence. The encoder also lets every position look at every other position in both directions, which matters for finding contacts.

<p align="center">
  <img src="images/transformer-architecture.png" alt="The transformer architecture from Attention Is All You Need; this project builds only the left half, the encoder" width="380">
  <br>
  <em>The transformer from Vaswani et al. (2017). This project builds the left half.</em>
</p>

---

## The research question

> This is the question that got me started, and it is the part v1 does **not** answer. The model and the plumbing below are all built. The contact evaluation is not. Keeping it here because it explains why the project is shaped the way it is, and because it is where I'd pick this up again.

To get good at filling in blanks, a model has to learn which positions depend on each other, and in a protein the positions that depend on each other most are usually the ones touching in 3D.

So: **do the attention maps of a small transformer, trained only on sequences, recover real 3D contacts? And how does that compare to the classical method?**

The classical method uses evolution: line up the same protein from many species, and positions that mutate together are probably touching. The plan was 6,480 sequences from seven subfamilies of the Ras superfamily (fetched from UniProt by `dataset.py`), scored against the experimental crystal structure `2FN4` from the PDB, comparing three approaches:

```mermaid
flowchart LR
    A["Protein family<br/>(from Pfam)"] --> B["Evolution statistics<br/>(DCA)"]
    A --> C["My small transformer<br/>(attention maps)"]
    A --> D["ESM-2 35M<br/>(attention maps)"]
    B --> E["Predicted contacts"]
    C --> E
    D --> E
    E --> F["Score against real 3D structure<br/>(from the PDB)"]
```

| Method | What it is |
|---|---|
| Evolution statistics (DCA) | Classical, no neural network |
| My small transformer | Trained on one family at a time |
| ESM-2 (35M) | Large model trained on millions of proteins |

---

## How the model works

```mermaid
flowchart TD
    A["Protein string<br/>MKTAYIAK..."] --> B["encode<br/>→ 512 token IDs"]
    B --> C["Embedding table (23 × 64)<br/>+ Position table (512 × 64)"]
    C --> D["512 × 64"]
    D --> E
    subgraph BLOCK["Encoder block × 4"]
        E["Layer norm"] --> F["Multi-head attention<br/>4 heads × 16"]
        F --> G["+ residual"]
        G --> H["Layer norm"]
        H --> I["Feed-forward<br/>64 → 256 → GELU → 64"]
        I --> J["+ residual"]
    end
    J --> K["Final layer norm"]
    K --> L["Linear 64 → 23"]
    L --> M["Guess for each masked amino acid"]
    F -. "attention maps<br/>4 × 512 × 512" .-> N["Compare with real 3D contacts"]
```

| | |
|---|---|
| Architecture | Transformer encoder (pre-norm) |
| Vocabulary | 23 tokens: 20 amino acids + `[PAD]`, `[MASK]`, `[UNK]` |
| Max length | 512 |
| Vector size | 64 |
| Heads | 4 (16 each) |
| Feed-forward | 64 → 256 → 64, GELU |
| Blocks | 4 (planned) |
| Training task | Masked amino acid prediction |

### Step-by-step architecture

How a masked protein sequence moves through [`model.py`](model.py):

<p align="center">
  <img src="images/fig1_overview.png" alt="Overview of the encoder forward pass and attention-map contact extraction" width="820">
</p>

<p align="center">
  <img src="images/fig2_embedding.png" alt="Token and positional embedding lookup tables summed into input matrix X" width="780">
</p>

<p align="center">
  <img src="images/fig8_block.png" alt="Pre-norm encoder block with residual connections around attention and feed-forward sublayers" width="820">
</p>

<p align="center">
  <img src="images/fig6_layernorm.png" alt="Layer normalization across the 64-dimensional vector at each sequence position" width="760">
</p>

<p align="center">
  <img src="images/fig5_multihead.png" alt="Multi-head attention splitting Q, K, and V across 4 heads of size 16" width="820">
</p>

<p align="center">
  <img src="images/fig3_attention_scores.png" alt="Scaled dot-product scores QK^T / sqrt(d_h), PAD column masking, and row-wise softmax" width="780">
</p>

<p align="center">
  <img src="images/fig4_attention_values.png" alt="Attention output built by blending value vectors with softmax attention weights" width="780">
</p>

<p align="center">
  <img src="images/fig7_feedforward.png" alt="Position-wise feed-forward network expanding from 64 to 256 with GELU and projecting back to 64" width="760">
</p>

<details>
<summary>Handwritten backward-pass derivations (softmax cross-entropy, FFNN, and attention)</summary>

<p align="center">
  <img src="images/derivation_01_softmax_ce_1.jpg" alt="Softmax and cross-entropy setup" width="380">
  <img src="images/derivation_02_softmax_ce_2.jpg" alt="Softmax cross-entropy derivative, case i = t" width="380">
  <img src="images/derivation_03_softmax_ce_3.jpg" alt="Softmax cross-entropy derivative, case i != t and per-slot gradient P - Y" width="380">
  <img src="images/derivation_04_ffnn_shapes.jpg" alt="Feed-forward input and weight matrix shapes" width="380">
  <img src="images/derivation_05_ffnn_linear_backward.jpg" alt="Linear layer derivative with respect to weights and bias" width="380">
  <img src="images/derivation_06_ffnn_matrix_grads.jpg" alt="Matrix-form gradients for linear layer weights, bias, and input" width="380">
  <img src="images/derivation_07_attention_forward.jpg" alt="Multi-head attention forward equations and tensor dimensions" width="380">
  <img src="images/derivation_08_attention_flow.jpg" alt="Multi-head attention computation graph" width="380">
  <img src="images/derivation_09_attention_softmax_1.jpg" alt="Attention softmax derivative for off-diagonal entries" width="380">
  <img src="images/derivation_10_attention_softmax_2.jpg" alt="Attention softmax derivative for diagonal entries and chain rule" width="380">
  <img src="images/derivation_11_attention_backward.jpg" alt="Final attention backward equations for dL/dA, dL/dS, and dL/dV" width="380">
</p>

</details>

---

## Done so far

**Forward and backward pass (NumPy)**
- [x] Vocabulary: 20 amino acids + `[PAD]`, `[MASK]`, `[UNK]` = 23 tokens
- [x] `encode`: protein string -> 512 token IDs (padded, long sequences cropped to a random 512 window)
- [x] Embedding table (23 x 64) and positional table (512 x 64), learned
- [x] Multi-head attention: 4 heads of 16, with padding mask
- [x] Layer norm with gamma and beta (pre-norm)
- [x] Feed-forward: 64 -> 256 -> GELU -> 64
- [x] Modular `Model`, `Layer`, `Block`, and `OutputHead` classes with stacked blocks, `config.json` validation, and per-layer `.npz` checkpoints
- [x] Backward pass written by hand for all layers and verified against finite differences (`python tests/grad_check.py`)
- [x] `dataset.py`: fetches proteins from seven Ras superfamily subfamilies (Ras, Rab, Rho, Ran, Arf, Sar1, Rheb) and drops any that are too similar to one already kept, which leaves 6,480. Also fetches `2fn4.cif` from the PDB (this data sourcing pipeline was made using Claude)

**Training**
- [x] `train.py`: a simple masked language model loop with hand-written Adam
- [x] `test_train.py`: checks the gradients against finite differences and Adam against PyTorch
- [x] Moved from NumPy to CuPy so it runs on the GPU. I wrote the model in NumPy, and the switch to CuPy was done using AI (Claude). The maths is the same, and the pure NumPy version is in commit [`7dbfbe9`](https://github.com/Karunya-Py/protein-transformer-from-scratch/tree/7dbfbe9)

```
pip install -r requirements.txt
python dataset.py
python train.py
```

This now needs an NVIDIA GPU.

**The PyTorch version**
- [x] `model-pytorch.py`: the same encoder in PyTorch, batched, with autograd doing the derivatives. Pre-norm blocks, learned positional table, no biases on Q/K/V/O, the same GELU constants. 234,775 parameters, which is the same count as the from-scratch model.
- [x] `python model-pytorch.py parity`: loads the `.npz` checkpoints written by `model.py` into the PyTorch model, runs the same masked sequence through both, and compares the logits, all four attention maps, and every parameter gradient. The worst disagreement is `3.8e-06`, which is float32 rounding. So the backward pass I derived by hand is right.
- [x] The parity check also tests padding, which comparing against `model.py` cannot, because `model.py` only ever does one sequence at a time. It runs a protein alone, then padded out inside a batch next to a longer one, and checks the real positions come out the same. They do, exactly.

```
python model-pytorch.py parity    # needs the GPU, because model.py does
python model-pytorch.py train     # pure PyTorch, runs on CPU too
```

**Data and training**
- [x] Strictly remove highly similar sequences from the dataset
- [x] Sample a mix of proteins from the subfamilies of the Ras superfamily (Ras, Rab, Rho and so on)
- [x] Train on the new dataset (about 8,200 steps)
- [x] Comparison with ESM-2 (8M and 35M)
- [x] Build the same architecture in PyTorch and compare the two with the same hyperparameters (`model-pytorch.py`)

**Not done, and not planned for now** (see [Where this stops](#where-this-stops))
- [ ] A simple baseline that guesses from the neighbouring letters, and DCA
- [ ] Contact evaluation from attention maps

---

## Results

The model plays a fill-in-the-blank game. I hide 15% of the letters in a protein and it has to guess them. These are the scores on 518 proteins it never saw in training:

| | Loss (lower is better) | Letters right out of 100 |
|---|---|---|
| Always guessing the most common letters | 2.90 | 9.5 |
| **This model, from scratch** (about 235,000 weights) | **2.55** | **20.9** |
| **This model, PyTorch** (same architecture, same size) | **2.50** | **22.8** |
| ESM-2 8M (7.5 million weights) | 2.29 | 29.5 |
| ESM-2 35M (33.5 million weights) | 2.04 | 36.7 |

So it gets about twice as many right as simple guessing, and it is a bit over halfway from guessing to ESM-2 8M. ESM-2 is clearly better, but it is 32 times bigger and was trained on tens of millions of proteins. Mine was trained on 5,962, on my laptop, in about 48 minutes.

![Training and validation loss for both runs](images/training_curves.png)

The two runs use different validation proteins, so compare the shapes of the lines and not the exact heights.

### What happened

**1. The first run looked good, but it was memorising.** I trained on `PF00071` only, 3,000 steps on the CPU. The best validation score was 2.61 loss and 20.8%, but training was already at 38.3%. I continued it for another 1,100 steps. Training went up to 43.9% and validation stayed at about 2.60.

**2. The data was the problem.** 93% of those proteins had a near-copy in the dataset (3-letter chunk similarity above 0.3). The model could gain more by remembering them than by learning general patterns.

**3. I rebuilt the dataset.** It now has proteins from seven subfamilies, and a protein is dropped if it is more than 0.3 similar to one already kept. That left 6,480 proteins and no near-copies. In both runs, no validation protein is more than 0.3 similar to a training protein, so the copies made the first model memorise but did not leak into its validation score.

**4. I moved it to the GPU.** Switching from NumPy to CuPy made it about 1.5x faster. It still trains one protein at a time to keep the code simple. Batching would be much faster, and I will do that in PyTorch.

**5. The second run learned slowly, but properly.** It went through the data 22 times, and at the end training was at 2.53 and validation at 2.55, so there is almost no gap. In the first run the gap ended at 0.70.

**6. I gave both models the same test.** Both runs got about 21% on validation, but on different proteins. So I took the 464 validation proteins from the second run that are not similar to anything the first model trained on:

| | Letters right out of 100 |
|---|---|
| Always guessing the most common letter | 9.1 |
| First model | 12.6 |
| Second model | 21.2 |

The first model mostly learned its own narrow dataset. This test does favour the second model, because it trained on all seven subfamilies and for longer, so the improvement comes from the new data and the longer training together.

**7. I tested ESM-2 on the same thing.** Meta's published scores are on different proteins, so they can't be compared directly. I gave ESM-2 the same 518 proteins with the same letters hidden. It won.

**8. I rebuilt it in PyTorch and trained it again.** Same architecture, same 8,197 steps, same hyperparameters, same train/validation split. It finished at 2.485 training and 2.499 validation (22.8%), against 2.53 and 2.55 (20.9%) from scratch.

I don't read that small gap as PyTorch being better at the maths, because the gradients agree to `3.8e-06`. Two things differ. The PyTorch loss averages over every hidden position in the batch, so longer proteins pull harder, where `train.py` takes the mean per protein and then averages the 16. And a single run of each is not enough to separate that from ordinary run-to-run variance. The honest reading is that the two implementations train to the same place.

The useful part is the speed. The from-scratch version does one protein per forward pass and took about 48 minutes on the GPU. The PyTorch version does 16 at a time and took about 20 minutes **on the CPU**, because my PyTorch install is a CPU-only build. Batching, not the framework, is what bought that.

### What I don't know yet

- **What kind of patterns it learned.** Beating letter frequency is a low bar. It could be mostly using the letters right next to the hidden one. A simple baseline that only looks at the neighbours would show this.
- **If the attention finds contacts.** This is the actual research question, and it is the one thing v1 does not answer. See [Where this stops](#where-this-stops).
- **How much ESM-2 has already seen.** It was trained on a huge public database, so some of these 518 proteins were probably in it.
- It only knows the Ras superfamily, so these scores say nothing about other proteins.

All the numbers are in [`results/`](results/), including the PyTorch run in `run3_pytorch.csv`. Steps 1400, 1600 and 2200 of the second run are missing because I didn't save them in time. The ESM-2 test (`results/esm2_benchmark.py`) and the graph (`results/plot.py`) were made using Claude.

### The best part

Honestly, the best part of this whole project is watching it train. Every 200 steps it stops and checks itself on proteins it has never seen, and I sit there waiting for one number, the val loss, to see if it learned a little.

On the second run it got stuck. From step 1000 to 1200 the val loss went from 2.838 to 2.837, and I thought that was it. Then by step 1800 it was at 2.792 and dropping again. It's a tiny change, but when you derived the gradients yourself, seeing that number go down gives you a kind of rush.

---

## Where this stops

**I'm calling this v1 and parking it here.**

What exists is a protein transformer I built myself, from the maths up, that does a real job: give it a protein sequence with letters hidden and it predicts the missing amino acids. It gets 20.9% of them right where frequency guessing gets 9.5%, and it is verified correct, not just plausible. Same weights and same input as a PyTorch build of the same architecture produce the same logits, the same attention maps and the same gradients to `3.8e-06`. For a network where I derived every backward pass by hand, that is the result I actually wanted.

The next piece, reading 3D contacts out of the attention maps, is a different project. It needs real depth in protein structure, how contacts are defined and measured from a crystal structure, how to map a PDB chain onto my sequence positions, and how contact prediction is scored. It also needs the attention-map side: which heads to look at, how to pool across heads and layers, how to correct for the fact that neighbouring positions always attend to each other. Then DCA on top as the classical baseline. Each of those is weeks of reading before a single number means anything, and getting it wrong produces a plot that looks fine and says nothing.

So rather than rush that and publish a result I can't defend, I'm stopping at the part I can.

**What you can take from this repo**

- A transformer encoder with every forward and backward pass written by hand, checked against finite differences and against PyTorch
- The same architecture in PyTorch, batched, for anyone who wants to train it properly
- A clean, de-duplicated Ras superfamily dataset and the script that builds it
- Honest numbers against ESM-2, including the parts where ESM-2 wins

If I come back to it, [the research question](#the-research-question) is still sitting there, and the attention maps are already being returned by both models.

---

## References

- Vaswani et al. (2017). *Attention Is All You Need.*
- Rao et al. (2020). *Transformer protein language models are unsupervised structure learners.*
- Lin et al. (2023). *Evolutionary-scale prediction of atomic-level protein structure with a language model.* (ESM-2 / ESMFold)
- Jumper et al. (2021). *Highly accurate protein structure prediction with AlphaFold.*

## Videos that helped me

**Proteins**
- [Protein Structure and Folding](https://www.youtube.com/watch?v=hok2hyED9go) (Amoeba Sisters): a great simple intro to how proteins fold
- [AlphaFold - The Most Useful Thing AI Has Ever Done](https://www.youtube.com/watch?v=P_fHJIYENdI) (Veritasium): why protein folding is such a hard problem and how AlphaFold cracked it

**Transformers**
- [Attention in transformers, step-by-step](https://www.youtube.com/watch?v=eMlx5fFNoYc) (3Blue1Brown, Deep Learning Chapter 6): the clearest visual explanation of attention I've found
- [The full 3Blue1Brown Deep Learning series](https://www.3blue1brown.com/topics/neural-networks): neural networks from the ground up, through to transformers