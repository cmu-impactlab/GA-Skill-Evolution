"""Run configuration for the genetic algorithm."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass
class GAConfig:
    course_request: str
    skills_dir: Path
    output_dir: Path
    population_size: int = 6
    generation_limit: int = 100
    tournament_size: int = 2
    mutation_rate: float = 0.1
    max_workers: int = 10
    rng_seed: int | None = None
    resume: bool = False
