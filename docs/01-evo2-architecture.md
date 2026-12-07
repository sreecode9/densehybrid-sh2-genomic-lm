# Evo 2 and the StripedHyena 2 architecture

Study notes written while reading the Evo 2 release, the StripedHyena 2 systems
paper and the reference implementations ([evo2](https://github.com/ArcInstitute/evo2),
[savanna](https://github.com/Zymrael/savanna), vortex).

![Evo 2 / StripedHyena 2 architecture](../figures/evo2_stripedhyena2_architecture.png)

## What Evo 2 is

Evo 2 is a DNA language model trained autoregressively at single-nucleotide
resolution, with a context window of up to one million base pairs. In language-model
terms it predicts the next nucleotide the way a text model predicts the next word,
except the vocabulary is A/C/G/T/N and the context is a genome rather than a document.

It was trained on OpenGenome2, a corpus of roughly 9 trillion tokens drawn from
bacteria, archaea, eukaryotes and bacteriophages.

## Precision and hardware

| Precision | Memory for 40B parameters |
|---|---|
| FP32 | 160 GB |
| bfloat16 | 80 GB |
| FP8 | 40 GB |

The 1B, 20B and 40B variants need FP8 to stay within memory, which in turn needs
NVIDIA Hopper hardware and the Transformer Engine library. The 7B variant runs in
bfloat16 on standard compatible GPUs without Transformer Engine, which is why
`evo2_7b` is the practical entry point for most work.

Requirements for running the released models: Linux or WSL2, CUDA 12.1+, cuDNN 9.3+,
GCC 9+ or Clang 10+, Python 3.11–3.12, PyTorch 2.6–2.7, and Vortex for inference.

## The software stack

Three projects sit in a stack around the model:

- **Vortex** is the inference engine — GPU handling, Flash Attention, FP8/bfloat16
  conversion, sampling and deployment. `Evo2('evo2_7b')` goes through it.
- **Savanna** is the pretraining framework: it is what builds Evo 2 rather than what
  runs it. It borrows ZeRO sharding from DeepSpeed, repository structure and YAML
  configuration from GPT-NeoX, and FP8 support from Transformer Engine, then adds
  multi-hybrid model support, byte-level tokenization, a distributed hyperparameter
  tuner, a2a and p2p context parallelism, and scaling work for thousand-GPU clusters.
- **NVIDIA BioNeMo** offers an easier, higher-level route to fine-tuning, with an
  official Evo 2 tutorial.

Scale of the training runs reported for Savanna: StripedHyena 7B and Evo 1 7B on 256
GPUs each; Evo 2 7B on 256 GPUs over 2T tokens; Evo 2 40B on 2048 GPUs over 9T tokens
at 1M context.

## StripedHyena 2

StripedHyena 2 is a multi-hybrid architecture: attention layers interleaved with
three different convolutional operators, in a repeating striped pattern through
depth. Attention gives every position a global view; the convolutions capture local
and medium-range structure far more cheaply than attention does.

### The three Hyena operators

**Hyena-SE (short explicit).** A short depthwise convolution with explicit, learned
filter weights over a small window. Each output position is a weighted sum of a
handful of neighbouring nucleotides. This is the operator for short-range biological
signal: codons, start and stop codons, splice sites, small regulatory motifs.

**Hyena-MR (medium regularised).** Instead of one decay profile, several are blended
together — a fast-decaying one that concentrates on near neighbours, a slow-decaying
one that reaches further, and intermediate ones. The sum captures short, medium and
longer-range structure in a single operator, at medium range.

**Hyena-LI (long implicit).** The filter is not stored at all; a small MLP generates
it from positional features, so the filter can be as long as the sequence and the
weights are learned from data. This is the most flexible operator, and the one that
carries long-range, context-dependent structure.

Across the stack the layers cycle: attention, SE, attention, SE, attention, MR,
attention, MR, attention, LI, and so on, for 32 layers in the 7B model and 50 in the
40B.
