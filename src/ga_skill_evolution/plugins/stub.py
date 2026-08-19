"""In-repo stub plugins so the public CLI runs without a course-generation stack."""

from __future__ import annotations

from pathlib import Path

from ga_skill_evolution.genome import write_genome
from ga_skill_evolution.protocols import FitnessResult, Genome


class StubGenerator:
    """Writes the genome under ``output_dir/skills`` and a marker course folder."""

    def generate(self, genome: Genome, request: str, output_dir: Path) -> Path:
        output_dir = Path(output_dir)
        write_genome(genome, output_dir / "skills")
        course_dir = output_dir / "course"
        course_dir.mkdir(parents=True, exist_ok=True)
        (course_dir / "request.txt").write_text(request, encoding="utf-8")
        return course_dir


class StubEvaluator:
    """Always returns aggregated 0. Used for tests and dry runs."""

    def evaluate(self, course_dir: Path) -> FitnessResult:
        path = Path(course_dir) if course_dir is not None else None
        if path is None or not path.exists():
            return FitnessResult(scores={}, aggregated=0.0, course_dir=None)
        return FitnessResult(scores={}, aggregated=0.0, course_dir=path)
