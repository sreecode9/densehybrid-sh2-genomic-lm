# Contributions, benefits and extensions of Evo 2

A reading of what the Evo 2 paper actually established, and where it opens doors for
antimicrobial-resistance work.

## Key contributions

**Scale and dataset.** Evo 2 is a biological foundation model trained on 9 trillion
DNA base pairs spanning bacteria, archaea, eukaryotes and bacteriophages — the
OpenGenome2 dataset — with a 1 million token context window at single-nucleotide
resolution. Two versions were released: a 7B model trained on 2.4 trillion tokens and
a 40B model trained on 9.3 trillion. It is the largest fully open biological sequence
model published to date: training code, inference code, model parameters and the
complete dataset are all public.

**A new architecture.** StripedHyena 2 combines Short Explicit, Medium Regularised
and Long Implicit operators alongside attention. At 40B parameters it reaches up to a
3× speedup over a standard Transformer, supports the 1 Mb context window, and learns
better biological structure than StripedHyena 1 from the same amount of data.

**Zero-shot variant effect prediction across all domains of life.** Without
task-specific fine-tuning, Evo 2 predicts which mutations are harmful — from
noncoding pathogenic mutations to clinically significant BRCA1 variants. On noncoding
non-SNV variants it outperformed every model tested, supervised ones included, and on
BRCA1 noncoding variants it outperformed all other models. It is the first model to
do this across prokaryotes, archaea and eukaryotes simultaneously from one set of
weights.

**Mechanistic interpretability.** Sparse autoencoders applied to the model's internals
revealed features the model had developed on its own, with no biological labels in
training: prophage regions, CRISPR spacers, open reading frames, tRNA and rRNA genes,
alpha-helices and beta-sheets, exon–intron boundaries, transcription-factor binding
sites. One feature fires on both prophage regions and CRISPR spacers — the model
learned the relationship between phages and bacterial immune memory unsupervised.

**Genome-scale generation.** Prompted with human mitochondrial DNA, the model produced
16 kb sequences with the correct gene count. Prompted with *Mycoplasma genitalium*, it
generated 580 kb sequences in which 70% of annotated genes had significant protein
database hits, against 18% for Evo 1. Prompted with yeast chromosome III, it generated
330 kb with tRNAs, promoters and intronic gene structure.

**Inference-time guided generation.** Coupling the generative model to an external
scoring model, with no retraining, steers generation toward desired properties. DNA
with controllable chromatin accessibility was designed this way and validated in mouse
and human cells with a 92% success rate.

## Why this matters

**One model instead of many.** Proteins, RNA, gene regulation, bacteria and eukaryotes
previously needed separate specialised models. Evo 2 covers them from a single set of
weights because it learned DNA grammar shared across domains of life.

**Clinical variant interpretation without patient data.** A novel variant can be scored
for likely harm without clinical trial data or patient databases behind it.

**Phage therapy and AMR drug discovery.** The model demonstrably learned phage biology —
prophage regions, CRISPR spacers — and generates realistic prokaryotic sequence at
genome scale. That makes it a credible generative backbone for designing phages against
drug-resistant bacteria, which is the direction this project takes.

**Less wet-lab cost.** Inference-time guidance means conditioning the model for a new
application without an expensive training run, and a 92% hit rate on designed sequences
means far fewer experiments per useful result.
