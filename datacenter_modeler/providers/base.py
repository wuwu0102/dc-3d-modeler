from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path


class ReconstructionProviderError(RuntimeError):
    """Raised when reconstruction provider cannot complete requested action."""


class ReconstructionProvider(ABC):
    name: str

    @abstractmethod
    def run(self, project_dir: Path) -> dict:
        """Run reconstruction for a project and return manifest patch."""
