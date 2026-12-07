"""Byte-level DNA tokenizer.

Seven special tokens followed by the IUPAC nucleotide alphabet, mirroring the
tokenizer layout used by Evo 2."""

from typing import List

CLS_ID      = 0 #classification
SEP_ID      = 1 #seperation
BOS_ID      = 2 #beginning of sequence
MASK_ID     = 3 #mask
PAD_ID      = 4
RESERVED_ID = 5
UNK_ID      = 6 #unknown

_DNA_CHARACTERS = [
    'A', 'C', 'G', 'T', # the four standard bases→ IDs 7, 8, 9, 10
    'N', # ambiguous→ ID 11
    'R', 'Y', 'S', 'W', # IUPAC ambiguity codes→ IDs 12-15
    'K', 'M', 'B', 'D', # IDs 16-19
    'H', 'V', # IDs 20-21
    'U',
    '-',
]

_CHAR_TO_ID: dict = {
    "[CLS]": CLS_ID,
    "[SEP]": SEP_ID,
    "[BOS]": BOS_ID,
    "[MASK]": MASK_ID,
    "[PAD]": PAD_ID,
    "[RESERVED]": RESERVED_ID,
    "[UNK]": UNK_ID,
    **{ch: i + 7 for i, ch in enumerate(_DNA_CHARACTERS)},
}
_ID_TO_CHAR: dict = {v: k for k, v in _CHAR_TO_ID.items()}

VOCAB_SIZE_USED = len(_CHAR_TO_ID)


def dna_encode(seq: str) -> List[int]:
    seq = seq.upper()
    return [_CHAR_TO_ID.get(ch, UNK_ID) for ch in seq]


def dna_decode(ids: List[int]) -> str:
    skip = {CLS_ID, SEP_ID, BOS_ID, MASK_ID, PAD_ID, RESERVED_ID}
    chars = []
    for i in ids:
        if i in skip:
            continue
        ch = _ID_TO_CHAR.get(i, "?")

        if len(ch) == 1:
            chars.append(ch)
    return "".join(chars)
