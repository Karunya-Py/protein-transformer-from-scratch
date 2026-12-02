# Protein Transformer from Scratch

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-from%20scratch-013243?logo=numpy&logoColor=white)
![Status](https://img.shields.io/badge/status-forward%20pass%20done-yellow)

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

---

## What I'm doing

1. **Build a transformer encoder from scratch in NumPy:** embeddings, attention, layer norm, feed-forward, and later the full backward pass. No ML libraries, so I properly understand every operation.
2. **Train it as a masked language model:** hide some amino acids in a sequence and make the model guess them from the surrounding context.
3. **Verify it against PyTorch:** same weights, same input, the outputs and gradients should match.
4. **Scale up with PyTorch** once the from-scratch version is proven correct.
5. **Benchmark against ESM-2 (35M parameters)**, Meta's protein language model.

The original transformer from *Attention Is All You Need* was built for translation, so it has two halves. I'm only building the **left half, the encoder**, because I don't need to generate text, just understand the sequence. The encoder also lets every position look at every other position in both directions, which matters for finding contacts.

<!-- TODO: add images/transformer-architecture.png, then uncomment this block
<p align="center">
  <img src="images/transformer-architecture.png" alt="The transformer architecture from Attention Is All You Need; this project builds only the left half, the encoder" width="380">
  <br>
  <em>The transformer from Vaswani et al. (2017). This project builds the left half.</em>
</p>
-->

---

## The research question

To get good at filling in blanks, a model has to learn which positions depend on each other, and in a protein the positions that depend on each other most are usually the ones touching in 3D.

So: **do the attention maps of a small transformer, trained only on sequences, recover real 3D contacts? And how does that compare to the classical method?**

The classical method uses evolution: line up the same protein from many species, and positions that mutate together are probably touching. I'll compare three approaches on the same protein families:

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

---

## Done so far

**Forward pass (NumPy)**
- [x] Vocabulary: 20 amino acids + `[PAD]`, `[MASK]`, `[UNK]` = 23 tokens
- [x] `encode`: protein string → 512 token IDs (padded, long sequences cropped to a random 512 window)
- [x] Embedding table (23 × 64), learned
- [x] Positional table (512 × 64), learned
- [x] Multi-head attention: 4 heads of 16, with padding mask
- [x] Layer norm with gamma and beta (pre-norm)
- [x] Feed-forward: 64 → 256 → GELU → 64
- [x] One full encoder block, forward pass working

**Next up**
- [ ] Store all weights in one file, one set per block
- [ ] Stack 4 blocks
- [ ] Output head (64 → 23) and loss
- [ ] Backward pass, written by hand
- [ ] Training loop with Adam
- [ ] Verify against PyTorch
- [ ] Data: protein families from Pfam, structures from the PDB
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