import tiktoken

GPT_OSS_MODELS = frozenset(
    {"openai/gpt-oss-120b", "openai/gpt-oss-20b", "gpt-oss-120b", "gpt-oss-20b"}
)


class PromptTokenCounter:
    """Count GPT-OSS tokens and estimate prompt size for other models locally."""

    ENCODING_NAME = "o200k_harmony"

    def __init__(self, model: str) -> None:
        self.model = model
        encoding = self.ENCODING_NAME if model in GPT_OSS_MODELS else "o200k_base"
        self._encoding = tiktoken.get_encoding(encoding)

    def count(self, text: str) -> int:
        if not isinstance(text, str):
            raise TypeError("Token counter expects a string.")

        return len(self._encoding.encode_ordinary(text))


class GPTOSSTokenCounter(PromptTokenCounter):
    """Require the exact GPT-OSS encoding for experiments that depend on it."""

    SUPPORTED_MODELS = GPT_OSS_MODELS

    def __init__(self, model: str) -> None:
        if model not in self.SUPPORTED_MODELS:
            raise ValueError(f"Unsupported GPT-OSS model: {model}")
        super().__init__(model)
