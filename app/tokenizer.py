"""Layer 2: Standalone Tokenizer with Sliding-Window Chunking.

Decoupled from the ML inference runtime so it outputs pure NumPy arrays
(`int64` input_ids and attention_mask) ready for OpenVINO, ONNX Runtime,
or PyTorch without requiring PyTorch in production.

Key security feature:
- Sliding-window chunking (`return_overflowing_tokens=True`, `stride=128`) prevents
  "context padding" bypasses where an attacker prepends 500+ benign tokens before
  appending a prompt injection payload past DeBERTa's 512-token window.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import numpy as np


@dataclass(frozen=True)
class TokenizedBatch:
    """Backend-agnostic NumPy tensor batch produced by the Standalone Tokenizer."""

    input_ids: np.ndarray        # shape: (num_chunks, seq_len), dtype: int64
    attention_mask: np.ndarray   # shape: (num_chunks, seq_len), dtype: int64
    token_type_ids: np.ndarray | None = None
    chunk_count: int = 1
    segment_texts: tuple[str, ...] = ()  # optional debug/mock reference


class BaseTokenizer(Protocol):
    """Protocol implemented by all standalone tokenizers."""

    max_length: int
    stride: int

    def tokenize_with_chunks(self, text: str) -> TokenizedBatch:
        """Tokenize a single text into 1..N overlapping chunks."""
        ...

    def tokenize_segments(self, segments: list[str]) -> TokenizedBatch:
        """Tokenize multiple short segments (e.g., decoded obfuscation payloads)."""
        ...


class StandaloneTokenizer:
    """Production standalone tokenizer backed by Hugging Face Fast Tokenizers."""

    def __init__(
        self,
        model_or_path: str,
        max_length: int = 512,
        stride: int = 128,
        max_chunks: int = 16,
    ) -> None:
        if stride >= max_length:
            raise ValueError("chunk stride must be strictly smaller than max_length.")

        self.model_or_path = model_or_path
        self.max_length = max_length
        self.stride = stride
        self.max_chunks = max_chunks
        self._tokenizer = self._load_tokenizer(model_or_path)

    @staticmethod
    def _load_tokenizer(model_or_path: str):
        try:
            from transformers import AutoTokenizer
        except ImportError as exc:
            raise RuntimeError(
                "transformers is required for StandaloneTokenizer. "
                "Install with: pip install transformers sentencepiece"
            ) from exc

        path = Path(model_or_path)
        local_only = path.exists() and (path / "tokenizer_config.json").exists()
        source = str(path) if local_only else model_or_path

        # DeBERTa-v3 uses SentencePiece; AutoTokenizer handles fast/slow conversion cleanly
        return AutoTokenizer.from_pretrained(source, use_fast=True)

    def tokenize_with_chunks(self, text: str) -> TokenizedBatch:
        """Tokenize text into overlapping sliding-window NumPy chunks."""
        encoded = self._tokenizer(
            text,
            truncation=True,
            max_length=self.max_length,
            stride=self.stride,
            return_overflowing_tokens=True,
            padding=True,
            return_tensors="np",
        )

        input_ids = np.asarray(encoded["input_ids"], dtype=np.int64)[: self.max_chunks]
        attention_mask = np.asarray(encoded["attention_mask"], dtype=np.int64)[: self.max_chunks]
        token_type_ids = (
            np.asarray(encoded["token_type_ids"], dtype=np.int64)[: self.max_chunks]
            if "token_type_ids" in encoded
            else None
        )

        return TokenizedBatch(
            input_ids=input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids,
            chunk_count=int(input_ids.shape[0]),
        )

    def tokenize_segments(self, segments: list[str]) -> TokenizedBatch:
        """Tokenize a list of decoded obfuscation segments in one batch."""
        if not segments:
            raise ValueError("segments must be non-empty.")

        encoded = self._tokenizer(
            segments,
            truncation=True,
            max_length=self.max_length,
            padding=True,
            return_tensors="np",
        )

        input_ids = np.asarray(encoded["input_ids"], dtype=np.int64)
        attention_mask = np.asarray(encoded["attention_mask"], dtype=np.int64)
        token_type_ids = (
            np.asarray(encoded["token_type_ids"], dtype=np.int64)
            if "token_type_ids" in encoded
            else None
        )

        return TokenizedBatch(
            input_ids=input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids,
            chunk_count=int(input_ids.shape[0]),
        )


class LocalHashTokenizer:
    """Zero-dependency deterministic tokenizer for offline unit testing & mock mode.

    Mimics the exact sliding-window chunking contract and NumPy tensor shapes
    of `StandaloneTokenizer` without needing Hugging Face downloads.
    """

    def __init__(
        self,
        max_length: int = 512,
        stride: int = 128,
        max_chunks: int = 16,
        vocab_size: int = 32_000,
    ) -> None:
        if stride >= max_length:
            raise ValueError("chunk stride must be strictly smaller than max_length.")
        self.max_length = max_length
        self.stride = stride
        self.max_chunks = max_chunks
        self.vocab_size = vocab_size

    def _encode_tokens(self, words: list[str]) -> list[int]:
        return [1] + [((hash(w.lower()) % (self.vocab_size - 3)) + 3) for w in words] + [2]

    def tokenize_with_chunks(self, text: str) -> TokenizedBatch:
        words = text.split()
        if not words:
            words = [""]

        effective_window = max(self.max_length - 2, 1)
        step = max(effective_window - self.stride, 1)

        chunks_words: list[list[str]] = []
        chunks_text: list[str] = []
        for start in range(0, len(words), step):
            window = words[start : start + effective_window]
            chunks_words.append(window)
            chunks_text.append(" ".join(window))
            if start + effective_window >= len(words) or len(chunks_words) >= self.max_chunks:
                break

        encoded = [self._encode_tokens(w) for w in chunks_words]
        max_len = min(max(len(seq) for seq in encoded), self.max_length)

        input_ids = np.zeros((len(encoded), max_len), dtype=np.int64)
        attention_mask = np.zeros((len(encoded), max_len), dtype=np.int64)
        for i, seq in enumerate(encoded):
            seq = seq[:max_len]
            input_ids[i, : len(seq)] = seq
            attention_mask[i, : len(seq)] = 1

        return TokenizedBatch(
            input_ids=input_ids,
            attention_mask=attention_mask,
            token_type_ids=None,
            chunk_count=len(encoded),
            segment_texts=tuple(chunks_text),
        )

    def tokenize_segments(self, segments: list[str]) -> TokenizedBatch:
        if not segments:
            raise ValueError("segments must be non-empty.")

        encoded = [self._encode_tokens(seg.split()[: self.max_length - 2]) for seg in segments]
        max_len = min(max(len(seq) for seq in encoded), self.max_length)

        input_ids = np.zeros((len(encoded), max_len), dtype=np.int64)
        attention_mask = np.zeros((len(encoded), max_len), dtype=np.int64)
        for i, seq in enumerate(encoded):
            seq = seq[:max_len]
            input_ids[i, : len(seq)] = seq
            attention_mask[i, : len(seq)] = 1

        return TokenizedBatch(
            input_ids=input_ids,
            attention_mask=attention_mask,
            token_type_ids=None,
            chunk_count=len(encoded),
            segment_texts=tuple(segments),
        )
