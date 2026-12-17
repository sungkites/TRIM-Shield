"""Type-only stand-in for the external inference client. No network access."""
from typing import Protocol
class LlamaServerClient(Protocol):
    def chat(self, messages, tools, max_tokens, temperature):
        raise NotImplementedError("Supply an explicit inference client when compiling a real contract.")
