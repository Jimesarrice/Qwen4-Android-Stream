"""Qwen4 native tiktoken codec used by the Android harness."""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Iterable

import tiktoken
from tiktoken.load import load_tiktoken_bpe

PAT_STR = (
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)"
    r"|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+"
    r"|\p{N}"
    r"| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*"
    r"|\s*[\r\n]+"
    r"|\s+(?!\S)"
    r"|\s+"
)
BASE_SIZE = 248044
VOCAB_SIZE = 248320


class Qwen4Codec:
    """Adapter exposing the small tokenizer API used by run.py."""

    def __init__(self, vocab_file: Path | str):
        self.vocab_file = Path(vocab_file)
        mergeable = load_tiktoken_bpe(str(self.vocab_file))
        config = self.vocab_file.with_name("tokenizer_config.json")
        known: dict[int, str] = {}
        if config.is_file():
            raw = json.loads(config.read_text(encoding="utf-8"))
            for key, value in raw.get("added_tokens_decoder", {}).items():
                if isinstance(value, dict) and "content" in value:
                    known[int(key)] = value["content"]
        self.id_to_special = {
            i: known.get(i, f"<|reserved_token_{i}|>")
            for i in range(BASE_SIZE, VOCAB_SIZE)
        }
        special_to_id = {value: key for key, value in self.id_to_special.items()}
        self.model = tiktoken.Encoding(
            name="qwen4-native",
            pat_str=PAT_STR,
            mergeable_ranks=mergeable,
            special_tokens=special_to_id,
        )
        if self.model.n_vocab != VOCAB_SIZE:
            raise ValueError(f"unexpected Qwen4 vocabulary size: {self.model.n_vocab}")

    def encode(self, text: str, add_special_tokens: bool = False, *, allow_special: bool = True):
        del add_special_tokens
        if allow_special:
            ids = self.model.encode(text, allowed_special="all")
        else:
            ids = self.model.encode(text, disallowed_special=())
        return SimpleNamespace(ids=ids)

    def encode_ids(self, text: str, *, allow_special: bool = True) -> list[int]:
        return self.encode(text, allow_special=allow_special).ids

    def decode(self, token_ids: int | Iterable[int], skip_special_tokens: bool = True) -> str:
        ids = [token_ids] if isinstance(token_ids, int) else list(token_ids)
        data = bytearray()
        parts: list[str] = []
        def flush() -> None:
            if data:
                parts.append(bytes(data).decode("utf-8", errors="replace"))
                data.clear()
        for token_id in ids:
            token_id = int(token_id)
            special = self.id_to_special.get(token_id)
            if special is not None:
                flush()
                if not skip_special_tokens:
                    parts.append(special)
                continue
            data.extend(self.model.decode_single_token_bytes(token_id))
        flush()
        return "".join(parts)

    def decode_stream(self, token_ids: Iterable[int]) -> str:
        """Decode a growing token prefix without displaying a partial UTF-8 byte."""
        ids = list(token_ids)
        data = self.decode_bytes(ids)
        # A token may end in the middle of a UTF-8 sequence.  Ignoring only the
        # incomplete suffix keeps the next full recomputation prefix-stable;
        # using errors='replace' here would print U+FFFD and lose the next delta.
        return data.decode("utf-8", errors="ignore")

    def decode_bytes(self, token_ids: Iterable[int], skip_special_tokens: bool = True) -> bytes:
        data = bytearray()
        for token_id in token_ids:
            token_id = int(token_id)
            if token_id in self.id_to_special:
                if not skip_special_tokens:
                    data.extend(self.id_to_special[token_id].encode("utf-8"))
                continue
            data.extend(self.model.decode_single_token_bytes(token_id))
        return bytes(data)


def native_vocab_for(tokenizer_path: Path | str) -> Path | None:
    path = Path(tokenizer_path)
    candidates = [
        path if path.name == "tiktoken.model" else path.with_name("tiktoken.model"),
        path.parent.parent / "tiktoken.model"
        if path.parent.name == "tokenizer-compat"
        else path.parent / "tiktoken.model",
    ]
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    return None


def load_qwen4_codec(tokenizer_path: Path | str) -> Qwen4Codec | None:
    vocab = native_vocab_for(tokenizer_path)
    return Qwen4Codec(vocab) if vocab else None
