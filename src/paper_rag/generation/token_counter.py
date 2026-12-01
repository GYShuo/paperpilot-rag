import tiktoken


class GPTOSSTokenCounter:
    """Count ordinary text tokens using the GPT-OSS encoding."""

    ENCODING_NAME = "o200k_harmony"
    SUPPORTED_MODELS = frozenset(
        {
            "openai/gpt-oss-120b",
            "openai/gpt-oss-20b",
            "gpt-oss-120b",
            "gpt-oss-20b",
        }
    )

    def __init__(self, model: str) -> None:
        if model not in self.SUPPORTED_MODELS:
            raise ValueError(f"Unsupported GPT-OSS model: {model}")

        self.model = model
        self._encoding = tiktoken.get_encoding(self.ENCODING_NAME)

    def count(self, text: str) -> int:
        if not isinstance(text, str):
            raise TypeError("Token counter expects a string.")

        return len(self._encoding.encode_ordinary(text))
