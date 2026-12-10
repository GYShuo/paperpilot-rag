import os
from contextlib import nullcontext
from threading import RLock

import numpy as np

from paper_rag.retrieval.config import (
    DEFAULT_MODEL_NAME,
    RetrievalConfig,
    canonical_embed_model_name,
    resolve_embed_model_name,
)
from paper_rag.schemas import EmbeddingWindow

__all__ = [
    "DEFAULT_MODEL_NAME",
    "DEFAULT_QUERY_PREFIXES",
    "TextEmbedder",
    "default_query_prefix",
    "resolve_embed_device",
]

_BGE_ENGLISH_QUERY_PREFIX = (
    "Represent this sentence for searching relevant passages: "
)
_ARCTIC_QUERY_PREFIX = (
    "Represent this sentence for searching relevant passages: "
)
_E5_QUERY_PREFIX = "query: "

DEFAULT_QUERY_PREFIXES: dict[str, str] = {
    "BAAI/bge-small-en-v1.5": _BGE_ENGLISH_QUERY_PREFIX,
    "BAAI/bge-base-en-v1.5": _BGE_ENGLISH_QUERY_PREFIX,
    "BAAI/bge-large-en-v1.5": _BGE_ENGLISH_QUERY_PREFIX,
    "Snowflake/snowflake-arctic-embed-m-v1.5": _ARCTIC_QUERY_PREFIX,
    "Snowflake/snowflake-arctic-embed-m-v2.0": _ARCTIC_QUERY_PREFIX,
    "Snowflake/snowflake-arctic-embed-l-v2.0": _ARCTIC_QUERY_PREFIX,
    "intfloat/e5-small-v2": _E5_QUERY_PREFIX,
    "intfloat/e5-base-v2": _E5_QUERY_PREFIX,
    "intfloat/e5-large-v2": _E5_QUERY_PREFIX,
}

_LOWER_QUERY_PREFIXES: dict[str, str] = {
    name.lower(): prefix for name, prefix in DEFAULT_QUERY_PREFIXES.items()
}


def default_query_prefix(model_name: str) -> str:
    """Return the default query instruction prefix for known English embedding families."""
    canonical = canonical_embed_model_name(model_name)
    lowered = canonical.lower()
    if lowered in _LOWER_QUERY_PREFIXES:
        return _LOWER_QUERY_PREFIXES[lowered]

    short = lowered.rsplit("/", 1)[-1]
    if (lowered.startswith("baai/bge-") or short.startswith("bge-")) and "-en" in short:
        return _BGE_ENGLISH_QUERY_PREFIX
    if lowered.startswith("snowflake/snowflake-arctic-embed-") or short.startswith(
        "snowflake-arctic-embed-"
    ):
        return _ARCTIC_QUERY_PREFIX
    if lowered.startswith("intfloat/e5-") or short.startswith("e5-"):
        return _E5_QUERY_PREFIX
    return ""


def resolve_embed_device(device: str | None = None) -> str:
    """Resolve the embedding device from explicit override, env var, or hardware probe."""
    if device is not None:
        explicit = device.strip()
        if explicit and explicit.lower() != "auto":
            return explicit

    env_device = os.getenv("PAPERPILOT_EMBED_DEVICE")
    if env_device is not None:
        configured = env_device.strip()
        if configured and configured.lower() != "auto":
            return configured

    try:
        import torch

        if torch.cuda.is_available():
            return "cuda"
        mps = getattr(torch.backends, "mps", None)
        if mps is not None and mps.is_available():
            return "mps"
    except (ImportError, AttributeError, OSError, RuntimeError):
        return "cpu"

    return "cpu"


class TextEmbedder:
    """Encode documents and queries into normalized vectors."""

    def __init__(
        self,
        model_name: str | None = None,
        device: str | None = None,
        *,
        query_prefix: str | None = None,
        max_seq_length: int | None = None,
    ):
        from sentence_transformers import SentenceTransformer

        if model_name is not None:
            if not isinstance(model_name, str):
                raise TypeError("Model name must be a string.")
            if not model_name.strip():
                raise ValueError("Model name cannot be empty.")

        resolved_model = resolve_embed_model_name(model_name)
        uses_configured_model = (
            model_name is None
            or canonical_embed_model_name(resolved_model)
            == canonical_embed_model_name(resolve_embed_model_name())
        )
        config = RetrievalConfig() if uses_configured_model else None

        self.model_name = resolved_model
        self.device = resolve_embed_device(device)
        self._query_lock = RLock()
        self.model = SentenceTransformer(
            resolved_model,
            device=self.device,
        )

        effective_max_seq_length = (
            max_seq_length
            if max_seq_length is not None
            else (config.embedding_max_seq_length if config is not None else None)
        )
        if effective_max_seq_length is not None:
            if (
                isinstance(effective_max_seq_length, bool)
                or int(effective_max_seq_length) <= 0
            ):
                raise ValueError("max_seq_length must be positive.")
            self.model.max_seq_length = int(effective_max_seq_length)

        if query_prefix is not None:
            self.query_prefix = query_prefix
        elif config is not None and config.embedding_query_prefix is not None:
            self.query_prefix = config.embedding_query_prefix
        else:
            self.query_prefix = default_query_prefix(resolved_model)

        self.dimension = self.model.get_embedding_dimension()

        if self.dimension is None:
            raise RuntimeError("Cannot determine embedding dimension.")

        self.dimension = int(self.dimension)

    @property
    def max_seq_length(self) -> int:
        """Return the embedding model's maximum input length."""

        return int(self.model.max_seq_length)

    def count(self, text: str) -> int:
        """Count tokens using the embedding model's tokenizer.

        Special tokens are included in the returned count.
        Truncation is disabled to obtain the full token count.
        """

        if not isinstance(text, str):
            raise TypeError("Text must be a string.")

        lock = getattr(self, "_query_lock", None) or nullcontext()
        with lock:
            encoded = self.model.tokenizer(
                text,
                add_special_tokens=True,
                truncation=False,
                verbose=False,
            )

        return len(encoded["input_ids"])

    def _validate_embeddings(
        self,
        embeddings: np.ndarray,
        expected_count: int,
    ) -> np.ndarray:
        """Validate and normalize the embedding array representation."""

        vectors = np.asarray(embeddings, dtype=np.float32)

        if vectors.ndim != 2:
            raise ValueError("Embeddings must be a 2D array.")

        expected_shape = (expected_count, self.dimension)

        if vectors.shape != expected_shape:
            raise ValueError(
                f"Embedding shape mismatch: expected {expected_shape}, "
                f"got {vectors.shape}."
            )

        if not np.isfinite(vectors).all():
            raise ValueError("Embeddings contain invalid values.")

        return vectors

    def encode_documents(
        self,
        texts: list[str],
        batch_size: int = 32,
        show_progress_bar: bool = False,
    ) -> np.ndarray:
        """Encode multiple document texts."""

        if batch_size <= 0:
            raise ValueError("batch_size must be positive.")

        if not texts:
            return np.empty(
                (0, self.dimension),
                dtype=np.float32,
            )

        if any(not isinstance(text, str) or not text.strip() for text in texts):
            raise ValueError("Document texts must be non-empty strings.")

        lock = getattr(self, "_query_lock", None) or nullcontext()
        with lock:
            embeddings = self.model.encode(
                texts,
                batch_size=batch_size,
                convert_to_numpy=True,
                normalize_embeddings=True,
                show_progress_bar=show_progress_bar,
            )

        return self._validate_embeddings(
            embeddings,
            expected_count=len(texts),
        )

    def encode_windows(
        self,
        windows: list[EmbeddingWindow],
        batch_size: int = 32,
        show_progress_bar: bool = True,
    ) -> np.ndarray:
        """Encode embedding windows without exceeding model input length.

        Each window is validated against the current model tokenizer
        before encoding.

        The returned embedding rows preserve the input window order.
        """

        if batch_size <= 0:
            raise ValueError("batch_size must be positive.")

        if not windows:
            return np.empty(
                (0, self.dimension),
                dtype=np.float32,
            )

        max_length = self.max_seq_length

        texts = []
        lock = getattr(self, "_query_lock", None) or nullcontext()
        with lock:
            for window in windows:
                if not window.text.strip():
                    raise ValueError(f"Embedding window {window.window_id} is empty.")

                actual_count = self.count(window.text)

                if actual_count > max_length:
                    raise ValueError(
                        f"Embedding window {window.window_id} exceeds "
                        f"model maximum length: {actual_count} > {max_length}."
                    )

                if actual_count != window.token_count:
                    raise ValueError(
                        f"Token count mismatch for window {window.window_id}: "
                        f"stored={window.token_count}, actual={actual_count}. "
                        "Check whether the same tokenizer was used."
                    )

                texts.append(window.text)

            embeddings = self.model.encode(
                texts,
                batch_size=batch_size,
                convert_to_numpy=True,
                normalize_embeddings=True,
                show_progress_bar=show_progress_bar,
            )

        return self._validate_embeddings(
            embeddings,
            expected_count=len(windows),
        )

    def encode_query(self, query: str) -> np.ndarray:
        """Encode a single user query."""

        if not isinstance(query, str):
            raise TypeError("Query must be a string.")

        if not query.strip():
            raise ValueError("Query cannot be empty.")

        prefix = getattr(self, "query_prefix", "")
        encoded_query = f"{prefix}{query}" if prefix else query

        lock = getattr(self, "_query_lock", None) or nullcontext()
        with lock:
            embedding = self.model.encode(
                encoded_query,
                convert_to_numpy=True,
                normalize_embeddings=True,
            )

        vector = np.asarray(embedding, dtype=np.float32)

        if vector.shape != (self.dimension,):
            raise ValueError(
                f"Query embedding shape mismatch: expected "
                f"({self.dimension},), got {vector.shape}."
            )

        if not np.isfinite(vector).all():
            raise ValueError("Query embedding contains invalid values.")

        return vector
