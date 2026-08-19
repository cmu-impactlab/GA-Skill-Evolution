"""Public contracts. The GA never inspects course internals."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol, runtime_checkable


@dataclass
class Genome:
    """Ordered named text artifacts (typically SKILL.md bodies)."""

    files: list[tuple[str, str]]  # (relative_path, text)

    @property
    def texts(self) -> list[str]:
        return [text for _, text in self.files]


@dataclass
class FitnessResult:
    """Evaluator output. Selection uses ``aggregated``; ``scores`` are logged."""

    scores: dict[str, float] = field(default_factory=dict)
    aggregated: float = 0.0
    course_dir: Path | None = None


@runtime_checkable
class Generator(Protocol):
    def generate(self, genome: Genome, request: str, output_dir: Path) -> Path:
        """Materialize ``genome`` and produce an opaque course directory."""


@runtime_checkable
class Evaluator(Protocol):
    def evaluate(self, course_dir: Path) -> FitnessResult:
        """Score a generated course. Failed/missing course -> aggregated 0."""


@runtime_checkable
class LLMClient(Protocol):
    def complete(
        self,
        prompt: str,
        *,
        temperature: float = 1.0,
        max_tokens: int = 800,
    ) -> str:
        """Return a single chat completion string."""
