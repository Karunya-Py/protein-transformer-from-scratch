# Protein Transformer from Scratch

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-from%20scratch-013243?logo=numpy&logoColor=white)
![Status](https://img.shields.io/badge/status-training%20works%2C%20fixing%20overfitting-yellow)

A transformer encoder built from scratch in NumPy, trained on protein sequences, to see whether its attention can pick up which amino acids touch each other in 3D, using nothing but the sequence.

This is a learning project first: I want to properly understand attention by building every piece myself. But it's built around a real research question too (more on that below).

---

## Contents

- [Some background on proteins](#some-background-on-proteins)
- [What I'm doing](#what-im-doing)
- [The research question](#the-research-question)
- [How the model works](#how-the-model-works)
- [Done so far](#done-so-far)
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

## What I'm doing

1. **Build a transformer encoder from scratch in NumPy:** embeddings, attention, layer norm, feed-forward, and later the full backward pass. No ML libraries, so I properly understand every operation.
2. **Train it as a masked language model:** hide some amino acids in a sequence and make the model guess them from the surrounding context.
3. **Verify it against PyTorch:** same weights, same input, the outputs and gradients should match.
4. **Scale up with PyTorch** once the from-scratch version is proven correct.
5. **Benchmark against ESM-2 (35M parameters)**, Meta's protein language model.

The original transformer from *Attention Is All You Need* was built for translation, so it has two halves. I'm only building the **left half, the encoder**, because I don't need to generate text, just understand the sequence. The encoder also lets every position look at every other position in both directions, which matters for finding contacts.

<p align="center">
  <img src="images/transformer-architecture.png" alt="The transformer architecture from Attention Is All You Need; this project builds only the left half, the encoder" width="380">
  <br>
  <em>The transformer from Vaswani et al. (2017). This project builds the left half.</em>
</p>

---

## The research question

To get good at filling in blanks, a model has to learn which positions depend on each other, and in a protein the positions that depend on each other most are usually the ones touching in 3D.

So: **do the attention maps of a small transformer, trained only on sequences, recover real 3D contacts? And how does that compare to the classical method?**

The classical method uses evolution: line up the same protein from many species, and positions that mutate together are probably touching. I'm using 6,480 sequences from seven subfamilies of the Ras superfamily (fetched from UniProt by `dataset.py`) and scoring contacts against the experimental crystal structure `2FN4` from the PDB, comparing three approaches:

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

First run, on the old `PF00071` dataset (3,000 steps, about 24 minutes on a laptop CPU):

| | Loss | Accuracy on hidden letters |
|---|---|---|
| Guessing by amino acid frequency | 2.90 | 7.6% |
| Validation (270 proteins) | 2.61 | 20.8% |
| Training (3,112 proteins) | 2.00 | 38.3% |

These are from step 2,700, the best validation loss. Similar proteins are kept on the same side of the split, so validation tests proteins with no close relatives in training.

**Current problem: overfitting.** I continued the run for another 1,100 steps. Training accuracy rose to 43.9%, but validation stayed flat at about 2.60 loss and 22.6% accuracy. The likely reason is that many `PF00071` sequences are near-copies of each other, so the model gains more from memorising them than from learning general patterns.

**Next up**
- [x] Strictly remove highly similar sequences from the dataset
- [x] Sample a mix of proteins from the subfamilies of the Ras superfamily (Ras, Rab, Rho and so on)
- [ ] Train on the new dataset (about 8,200 steps)
- [ ] Build the same architecture in PyTorch and compare the two with the same hyperparameters
- [ ] Baselines and DCA
- [ ] Contact evaluation from attention maps
- [ ] Comparison with ESM-2 (35M)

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