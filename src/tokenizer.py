"""Subword tokenizer (Byte Pair Encoding).

We use HuggingFace `tokenizers` (already installed) rather than hand-rolling
BPE because tokenizer correctness isn't graded and a buggy tokenizer would
silently corrupt every downstream metric.

Vocab is capped at 500 (assignment requirement). The trained tokenizer is
saved to `checkpoints/bpe_tokenizer.json` so every run shares the exact
same vocabulary.
"""

from __future__ import annotations

from pathlib import Path
from typing import List, Optional

from tokenizers import Tokenizer
from tokenizers.models import BPE
from tokenizers.trainers import BpeTrainer
from tokenizers.pre_tokenizers import ByteLevel as ByteLevelPre
from tokenizers.decoders import ByteLevel as ByteLevelDec

from utils import CORPUS_PATH, TOKENIZER_PATH


SPECIAL_TOKENS = ["<unk>", "<pad>", "<bos>", "<eos>"]


def train_tokenizer(
    corpus_path: Path = CORPUS_PATH,
    save_path: Path = TOKENIZER_PATH,
    vocab_size: int = 500,
) -> Tokenizer:
    """Train a byte-level BPE tokenizer on the corpus and save it.

    Byte-level BPE is the same scheme used by GPT-2/3 — it operates on raw
    UTF-8 bytes, so it can never produce <unk> on text from the same corpus.
    Useful for our small vocabulary (500): we won't waste tokens on rare
    characters that don't appear.
    """
    tokenizer = Tokenizer(BPE(unk_token="<unk>"))
    tokenizer.pre_tokenizer = ByteLevelPre(add_prefix_space=False)
    # Pair the byte-level pre-tokenizer with its matching decoder so that
    # `decode(encode(text)) == text` (otherwise spaces come back as 'Ġ').
    tokenizer.decoder = ByteLevelDec()

    trainer = BpeTrainer(
        vocab_size=vocab_size,
        special_tokens=SPECIAL_TOKENS,
        show_progress=False,
        # min_frequency=2 by default — fine for ~280k tokens of corpus
    )
    tokenizer.train(files=[str(corpus_path)], trainer=trainer)

    save_path.parent.mkdir(parents=True, exist_ok=True)
    tokenizer.save(str(save_path))
    return tokenizer


def load_tokenizer(path: Path = TOKENIZER_PATH) -> Tokenizer:
    """Load a saved tokenizer; train one if it doesn't exist yet."""
    if not path.exists():
        return train_tokenizer(save_path=path)
    return Tokenizer.from_file(str(path))


def encode(tokenizer: Tokenizer, text: str) -> List[int]:
    return tokenizer.encode(text).ids


def decode(tokenizer: Tokenizer, ids: List[int]) -> str:
    return tokenizer.decode(ids)


def vocab_size(tokenizer: Tokenizer) -> int:
    return tokenizer.get_vocab_size()


# ---------------------------------------------------------------------------
# CLI sanity check: `python -m src.tokenizer` prints a few stats so we can
# eyeball that BPE actually learned reasonable subwords.
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    tok = load_tokenizer()
    print(f"Vocab size: {vocab_size(tok)}")

    sample = "First Citizen:\nBefore we proceed any further, hear me speak."
    ids = encode(tok, sample)
    print(f"\nSample text:\n  {sample!r}")
    print(f"\nEncoded ({len(ids)} tokens):\n  {ids}")
    print(f"\nDecoded:\n  {decode(tok, ids)!r}")

    # Show a handful of learned merges so we can see "ing", "the", etc.
    vocab = tok.get_vocab()
    multichar = sorted(
        [t for t in vocab if len(t) > 1 and not t.startswith("<")],
        key=lambda t: vocab[t],
    )
    print(f"\nFirst 30 learned multi-char tokens:")
    for t in multichar[:30]:
        print(f"  {vocab[t]:4d}  {t!r}")
