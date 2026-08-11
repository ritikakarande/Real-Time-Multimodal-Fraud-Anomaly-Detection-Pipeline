"""Text embedding backends for the model's text branch.

Two interchangeable embedders implement a common ``encode`` interface:

* :class:`HashingTextEmbedder` — a dependency-light, deterministic, fully
  offline embedder (hashing vectorizer). This is the default so training and
  tests run without downloading model weights.
* :class:`TransformerTextEmbedder` — extracts mean-pooled embeddings from a
  lightweight HuggingFace Transformer (e.g. ``all-MiniLM-L6-v2`` /
  ``distilbert-base-uncased``). ``torch``/``transformers`` are imported lazily
  so importing this module never requires them.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

import numpy as np
from sklearn.feature_extraction.text import HashingVectorizer


class HashingTextEmbedder:
    """Deterministic bag-of-words embedding via the hashing trick.

    Args:
        dim: Output embedding dimensionality.
        ngram_range: Word n-gram range fed to the hashing vectorizer.
    """

    def __init__(self, dim: int = 64, ngram_range: tuple[int, int] = (1, 2)) -> None:
        self.dim = dim
        self._vectorizer = HashingVectorizer(
            n_features=dim,
            alternate_sign=False,
            norm="l2",
            ngram_range=ngram_range,
        )

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        """Return an ``(len(texts), dim)`` float32 embedding matrix."""

        matrix = self._vectorizer.transform(list(texts))
        return matrix.toarray().astype(np.float32)


class TransformerTextEmbedder:
    """Mean-pooled sentence embeddings from a HuggingFace Transformer.

    The real model is built lazily on first use. For testing, an ``encode_fn``
    can be injected to bypass ``torch``/``transformers`` entirely.

    Args:
        model_name: HuggingFace model id.
        dim: Embedding dimensionality (hidden size of the model).
        max_length: Tokenizer truncation length.
        encode_fn: Optional injected encoder ``(texts) -> np.ndarray`` used by
            tests; when provided the transformer stack is never loaded.
    """

    def __init__(
        self,
        model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
        dim: int = 384,
        max_length: int = 64,
        encode_fn: Callable[[Sequence[str]], np.ndarray] | None = None,
    ) -> None:
        self.model_name = model_name
        self.dim = dim
        self.max_length = max_length
        self._encode_fn = encode_fn
        self._model = None
        self._tokenizer = None

    def _lazy_build(self) -> None:  # pragma: no cover - requires torch/transformers
        if self._model is None:
            from transformers import AutoModel, AutoTokenizer

            self._tokenizer = AutoTokenizer.from_pretrained(self.model_name)
            self._model = AutoModel.from_pretrained(self.model_name)
            self._model.eval()

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        """Return an ``(len(texts), dim)`` float32 embedding matrix."""

        if self._encode_fn is not None:
            return np.asarray(self._encode_fn(list(texts)), dtype=np.float32)

        # pragma: no cover below — exercised only with a real transformer stack.
        import torch  # pragma: no cover

        self._lazy_build()  # pragma: no cover
        with torch.no_grad():  # pragma: no cover
            encoded = self._tokenizer(
                list(texts),
                padding=True,
                truncation=True,
                max_length=self.max_length,
                return_tensors="pt",
            )
            output = self._model(**encoded)
            token_embeddings = output.last_hidden_state
            mask = encoded["attention_mask"].unsqueeze(-1).float()
            summed = (token_embeddings * mask).sum(dim=1)
            counts = mask.sum(dim=1).clamp(min=1e-9)
            pooled = (summed / counts).cpu().numpy()
        return pooled.astype(np.float32)


def build_text_embedder(kind: str = "hashing", **kwargs):
    """Factory for text embedders.

    Args:
        kind: ``"hashing"`` (default, offline) or ``"transformer"``.
        **kwargs: Passed through to the selected embedder.
    """

    if kind == "hashing":
        return HashingTextEmbedder(**kwargs)
    if kind == "transformer":
        return TransformerTextEmbedder(**kwargs)
    raise ValueError(f"Unknown embedder kind: {kind!r}")


__all__ = ["HashingTextEmbedder", "TransformerTextEmbedder", "build_text_embedder"]
