from abc import ABC, abstractmethod
from typing import Optional, Dict, Any


class BaseLLMProvider(ABC):
    """Abstract base class for all LLM providers."""

    @abstractmethod
    def generate_response(
        self,
        prompt: str,
        system_instruction: Optional[str] = None,
        context: Optional[str] = None,
        mode: Optional[str] = None,
    ) -> str:
        """
        Generate a text response.

        Args:
            prompt:             User-facing query.
            system_instruction: Role/persona override.
            context:            Injected conversation history.
            mode:               Response style — "concise" | "detailed" | "conversational".
        """

    @abstractmethod
    def get_structured_response(self, prompt: str, schema: Any) -> Dict[str, Any]:
        """Generate and parse a structured (JSON) response."""
