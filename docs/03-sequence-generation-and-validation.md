# Sequence generation and validation

After training on 285 real phage genomes, the model was asked to continue real
sequence rather than start from noise, and the output was then checked against
biological criteria before anything downstream.

![Validation flow](../figures/generated_lysin_validation_flow.png)

## Generation

The first 50 nucleotides were read directly from five real phage FASTA files and used
as prompts. The model generated 550 further nucleotides after each prompt, giving
600 nt per sequence, written back out as FASTA.

The five source genomes used as prompts:

- *Actinoplanes* phage phiAsp2
- *Arthrobacter* phage Hestia (complete)
- *Arthrobacter* phage Abba
- *Arthrobacter* phage Abidatro
- *Arthrobacter* phage Adaia

Sampling used `temperature=0.8` and `top_k=50`, so each position is drawn from the 50
most likely nucleotides with mild randomness — grounded in the prompt but not a copy
of it.

## Validation

Each sequence was checked on five criteria. The question behind all of them: does this
generated sequence carry the same basic biological properties as a real phage genome?

### 1. GC content

The percentage of G and C bases is a stable signature of a genome. Real phage genomes
sit consistently between 35% and 65%; a sequence at 5% or 95% would mean the model had
produced repetitive nonsense.

| Sequence | Source genome | GC content | Result |
|---|---|---|---|
| 1 | *Actinoplanes* phage phiAsp2 | 52.0% | PASS |
| 2 | *Arthrobacter* Hestia | 52.0% | PASS |
| 3 | *Arthrobacter* phage Abba | 53.0% | PASS |
| 4 | *Arthrobacter* phage Abidatro | 56.0% | PASS |
| 5 | *Arthrobacter* phage Adaia | 50.8% | PASS |

All five fall inside the realistic range, which says the model picked up the nucleotide
composition of real *Arthrobacter* and *Actinoplanes* phages.

### 2. N content

N marks a position where no specific base could be predicted confidently. The threshold
is below 10%, because high N content makes a sequence useless for annotation tools.

All five sequences came back at 0.0% N — the model committed to a base at every
position.

### 3. Nucleotide balance

In real DNA, A pairs with T and G with C, so the four percentages should be broadly
comparable rather than wildly skewed.

| Sequence | A | T | G | C |
|---|---|---|---|---|
| 1 | 24.8% | 23.2% | 23.5% | 28.5% |
| 2 | 27.5% | 20.5% | 24.5% | 27.5% |
| 3 | 26.2% | 20.8% | 23.2% | 29.8% |
| 4 | 23.3% | 20.7% | 27.2% | 28.8% |
| 5 | 28.3% | 20.8% | 22.7% | 28.2% |

### 4. Open reading frames

An ORF runs from a start codon (ATG) to a stop codon (TAA, TAG or TGA). Every real
gene has that structure, so an ORF of at least 100 bp is evidence of gene-like
structure rather than random letters. All three reading frames were searched, since a
gene can begin at any position modulo 3.

| Sequence | ORFs found | Result |
|---|---|---|
| 1 | 3 | PASS |
| 2 | 1 | PASS |
| 3 | 2 | PASS |
| 4 | 1 | PASS |
| 5 | 4 | PASS |

This check matters most for the lysin work downstream: lysins are encoded as genes, so
ORFs are what gets extracted, translated to protein and searched against known lysin
databases. Sequence 5, with four ORFs, is the richest candidate.

### 5. K-mer diversity

Counting distinct 4-mers measures how varied the sequence is. A real 600 nt phage
sequence typically holds 150–250 unique 4-mers; below 50 would mean the model was
looping on a few short patterns.

| Sequence | Unique 4-mers | Result |
|---|---|---|
| 1 | 218 | PASS |
| 2 | 219 | PASS |
| 3 | 220 | PASS |
| 4 | 232 | PASS |
| 5 | 214 | PASS |

All five sit comfortably above the threshold, so the generated sequence is varied
rather than repetitive.
