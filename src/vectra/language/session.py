"""Local structured session and text serialization for future assistant research."""
from dataclasses import dataclass

from .tokenizer import ByteTokenizer


@dataclass(frozen=True)
class Message:
    role: str
    text: str


def serialize_prompt(messages, assistant_prefix=True):
    roles = {"system": "System", "user": "User", "assistant": "Assistant"}
    if type(assistant_prefix) is not bool:
        raise ValueError("assistant_prefix must be boolean")
    lines = []
    for message in messages:
        if not isinstance(message, Message) or message.role not in roles or not isinstance(message.text, str):
            raise ValueError("Invalid role or message")
        lines.append(f"{roles[message.role]}: {message.text}")
    if assistant_prefix:
        lines.append("Assistant: ")
    return "\n".join(lines)


class Session:
    """Bounded memory for structured messages, plus explicit untrained inference."""

    def __init__(self, model, tokenizer=None, *, max_prompt_bytes=4096, max_messages=64):
        self.model = model
        self.tokenizer = ByteTokenizer() if tokenizer is None else tokenizer
        expected = model.tokenizer_metadata()
        if (self.tokenizer.vocab_size != expected["vocab_size"]
                or self.tokenizer.vocab_hash != expected["sha256"]
                or (self.tokenizer.pad_id, self.tokenizer.bos_id, self.tokenizer.eos_id,
                    self.tokenizer.unk_id) != (0, 1, 2, 3)):
            raise ValueError("Tokenizer vocabulary or special IDs do not match the model")
        if not all(type(n) is int and n > 0 for n in (max_prompt_bytes, max_messages)):
            raise ValueError("Session bounds must be positive integers")
        self.max_prompt_bytes = max_prompt_bytes
        self.max_messages = max_messages
        self._messages = ()

    @property
    def messages(self):
        return self._messages

    def add(self, role, text):
        proposed = (*self._messages, Message(role, text))
        if (len(proposed) > self.max_messages
                or len(serialize_prompt(proposed).encode("utf-8")) > self.max_prompt_bytes):
            raise ValueError("Session prompt exceeds capacity")
        self._messages = proposed

    def reset(self):
        self._messages = ()

    def infer(self, *, allow_untrained=False, **sampling):
        if allow_untrained is not True:
            raise ValueError("Experimental inference requires explicit allow_untrained=True")
        ids = self.tokenizer.encode(serialize_prompt(self._messages), add_bos=True)
        generated, state = self.model.generate(ids, **sampling)
        return self.tokenizer.decode(generated), generated, state
