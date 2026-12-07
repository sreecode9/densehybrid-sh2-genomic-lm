# From generated sequence to an AMR drug candidate

Where this project is headed: using a generative genomic model to produce phage
sequence, then extracting the part of it that can realistically be made and tested in
a laboratory.

![AMR phage therapy pipeline](../figures/amr_phage_therapy_pipeline.png)

## Why AI-generated phage sequence is useful

**Custom phage design for AMR.** AI can design phages aimed at drug-resistant bacteria
that no natural phage currently covers. The Arc Institute's one-year retrospective on
Evo 2 reports that the team generated 285 entirely artificial phage sequences that had
never existed in nature, built them physically, and tested them against bacteria; 16 of
the 285 replicated inside the bacteria and killed them.

**Precise host tropism.** Those 16 working designs killed their target bacteria without
touching unrelated strains. Natural phages have some host specificity, but it is hard to
predict or control. A generated phage can be designed with a target in mind — the
resistant strain causing harm, and nothing else in the patient's microbiome.

**Lysin extraction when the whole phage cannot be made.** Physically reproducing an
AI-generated phage is difficult: it needs a living bacterial host to replicate in, and
the process is uncertain. But the whole phage is not required. Every phage genome
carries a lysin gene, and the lysin is an enzyme that breaks the bacterial cell wall and
kills the cell. A protein is a far simpler object than a phage: take the lysin gene from
the generated sequence, express it in *E. coli*, purify the protein, and test it
directly against resistant bacteria.

**One model, many questions.** The same architecture has been applied to Alzheimer's
risk from human genome variants, farm animal genetics and 3D genome organisation, and
shows in-context learning comparable to large language models. The model that writes
phage sequence is the model that reads disease mutations.

## The lysin discovery workflow

![Lysin discovery workflow](../figures/lysin_discovery_workflow.png)

The computational stage runs entirely on a machine:

1. The model generates a novel phage DNA sequence.
2. Sequence validation — GC content, ORFs, k-mer diversity, N content (see
   [03-sequence-generation-and-validation.md](03-sequence-generation-and-validation.md)).
3. iPHoP / CHERRY predict which bacteria the sequence would target.
4. Pharokka annotation labels genes and locates the endolysin region.
5. The protein sequence is translated out and run through a BLAST homology search:
   above 90% identity it is not novel and is discarded, 70–90% marks a novel variant
   worth pursuing, below 40% needs structural evidence.
6. AlphaFold or ESMFold predicts the 3D structure, which is compared against known
   lysins in the PDB by TM-score. Above 0.7 is confirmed; below 0.5 is discarded.

What passes goes to the wet lab: the gene is chemically synthesised, cloned into an
expression vector, expressed in *E. coli*, purified, and tested against MRSA,
*Klebsiella*, *Pseudomonas* and other resistant strains.

## The longer-term design

The pipeline figure at the top sketches the full arc: start from the WHO priority
pathogen list, use CRISPR spacer analysis to find which phages already target those
bacteria, collect their genomes from NCBI, fine-tune the model once, and then generate
conditionally per host. The end state is a pre-built library of validated lysins, one
set per priority pathogen, so that when a patient arrives with a resistant infection,
rapid sequencing identifies the strain and treatment can start from the library within
hours instead of days.

That end state is a research direction, not a result. What exists today in this
repository is the model, the training pipeline, the generation step and the first
validation layer.
