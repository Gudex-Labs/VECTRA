"""Deterministic UTF-8 encoding without vocabulary training."""
import codecs
from hashlib import sha256
from numbers import Integral
from typing import Iterable, Protocol, Sequence

PAD, BOS, EOS, UNK = range(4)
_SPECIAL = ("<PAD>", "<BOS>", "<EOS>", "<UNK>")
BYTE_MODES = ("skip", "show")
VOCAB_SIZE = 260
_TOKEN_HASH = sha256(b"vectra-utf8-v1\0PAD\0BOS\0EOS\0UNK\0" + bytes(range(256))).hexdigest()


class LocalTokenizer(Protocol):
    """Interface for a user-supplied tokenizer with a fixed local vocabulary."""
    vocab_size: int
    pad_id: int
    bos_id: int
    eos_id: int
    unk_id: int
    vocab_hash: str

    def encode(self, text: str, add_bos: bool = False, add_eos: bool = False) -> list[int]: ...
    def decode(self, ids: Iterable[int], *, errors: str = "replace", special: str = "skip") -> str: ...


def _token(id, vocab_size=VOCAB_SIZE):
    if isinstance(id, bool) or not isinstance(id, Integral) or not 0 <= id < vocab_size:
        raise ValueError(f"Invalid token ID: {id!r}")
    return int(id)


class IncrementalByteDecoder:
    def __init__(self, errors="replace", special="skip"):
        if errors not in ("strict", "replace") or special not in BYTE_MODES:
            raise ValueError("Invalid UTF-8 errors or special token policy")
        self._decoder = codecs.getincrementaldecoder("utf-8")(errors=errors)
        self._finished = False
        self._special = special

    def decode(self, ids: Iterable[int], *, final: bool = False) -> str:
        if self._finished:
            raise ValueError("Decoder has finished")
        tokens = [_token(item) for item in ids]
        out = []
        chunk = bytearray()
        for id in tokens:
            if id >= 4:
                chunk.append(id-4)
            elif self._special == "show":
                out.append(self._decoder.decode(bytes(chunk), final=True))
                self._decoder.reset()
                chunk.clear()
                out.append(_SPECIAL[id])
        out.append(self._decoder.decode(bytes(chunk), final=final))
        self._finished = final
        return "".join(out)


class ByteTokenizer:
    vocab_size = VOCAB_SIZE
    pad_id, bos_id, eos_id, unk_id = PAD, BOS, EOS, UNK
    vocab_hash = _TOKEN_HASH

    def encode(self, text: str, add_bos: bool = False, add_eos: bool = False) -> list[int]:
        if not isinstance(text, str) or type(add_bos) is not bool or type(add_eos) is not bool:
            raise ValueError("Expected Unicode text and boolean flags")
        return ([BOS] if add_bos else []) + [4+byte for byte in text.encode("utf-8")] + ([EOS] if add_eos else [])

    def decode(self, ids: Iterable[int], *, errors: str = "replace", special: str = "skip") -> str:
        return self.incremental(errors, special).decode(ids, final=True)

    def incremental(self, errors: str = "replace", special: str = "skip") -> IncrementalByteDecoder:
        return IncrementalByteDecoder(errors, special)

    def metadata(self):
        return {"kind": "utf8_bytes", "vocab_size": self.vocab_size, "sha256": self.vocab_hash,
                "special_tokens": dict(zip(("PAD", "BOS", "EOS", "UNK"), range(4)))}


def causal_pairs(ids: Sequence[int], vocab_size: int = VOCAB_SIZE):
    """Return shifted inputs, targets and valid rows for one supplied sequence."""
    tokens = [_token(item, vocab_size) for item in ids]
    inputs, targets = tokens[:-1], tokens[1:]
    return inputs, targets, [a != PAD and b != PAD for a, b in zip(inputs, targets)]
