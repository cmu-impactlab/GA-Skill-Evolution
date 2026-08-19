from pathlib import Path

from ga_skill_evolution.config import GAConfig
from ga_skill_evolution.engine import run_evolution
from ga_skill_evolution.genome import write_genome
from ga_skill_evolution.persistence import load_results_log, load_state
from ga_skill_evolution.protocols import FitnessResult, Genome


class FakeLLM:
    def __init__(self) -> None:
        self.calls = 0

    def complete(self, prompt: str, *, temperature: float = 1.0, max_tokens: int = 800) -> str:
        self.calls += 1
        return f"# variant {self.calls}\n{prompt[-40:]}"


class CountingGenerator:
    def __init__(self) -> None:
        self.calls = 0

    def generate(self, genome: Genome, request: str, output_dir: Path) -> Path:
        self.calls += 1
        course = Path(output_dir) / "course"
        course.mkdir(parents=True, exist_ok=True)
        (course / "request.txt").write_text(request, encoding="utf-8")
        write_genome(genome, course / "applied_skills")
        return course


class FixedEvaluator:
    def __init__(self, score: float = 0.4) -> None:
        self.score = score

    def evaluate(self, course_dir: Path) -> FitnessResult:
        return FitnessResult(
            scores={"stub": self.score},
            aggregated=self.score,
            course_dir=Path(course_dir),
        )


def _baseline_skills(tmp_path: Path) -> Path:
    skills = tmp_path / "skills"
    (skills / "explanations").mkdir(parents=True)
    (skills / "explanations" / "SKILL.md").write_text("# Explanations\nBe clear.\n")
    return skills


def test_engine_one_generation(tmp_path: Path):
    skills = _baseline_skills(tmp_path)
    out = tmp_path / "run"
    config = GAConfig(
        course_request="Teach lists",
        skills_dir=skills,
        output_dir=out,
        population_size=2,
        generation_limit=1,
        tournament_size=2,
        mutation_rate=0.0,
        max_workers=2,
        rng_seed=1,
    )
    generator = CountingGenerator()
    evaluator = FixedEvaluator(0.42)
    best = run_evolution(config, generator, evaluator, FakeLLM())

    assert generator.calls == 2
    assert best.files
    state = load_state(out)
    assert state["completed_generations"] == 1
    assert state["best_ever_score"] == 0.42
    results = load_results_log(out)
    assert (0, 0) in results
    assert (0, 1) in results
    assert (out / "best_ever" / "skills" / "explanations" / "SKILL.md").is_file()


def test_engine_resume_skips_cached_evals(tmp_path: Path):
    skills = _baseline_skills(tmp_path)
    out = tmp_path / "run"
    config = GAConfig(
        course_request="Teach lists",
        skills_dir=skills,
        output_dir=out,
        population_size=2,
        generation_limit=1,
        tournament_size=2,
        mutation_rate=0.0,
        max_workers=2,
        rng_seed=3,
    )
    generator = CountingGenerator()
    run_evolution(config, generator, FixedEvaluator(0.3), FakeLLM())
    first_calls = generator.calls

    resume = GAConfig(
        course_request="Teach lists",
        skills_dir=skills,
        output_dir=out,
        population_size=2,
        generation_limit=1,
        tournament_size=2,
        mutation_rate=0.0,
        max_workers=2,
        resume=True,
    )
    run_evolution(resume, generator, FixedEvaluator(0.3), FakeLLM())
    assert generator.calls == first_calls
