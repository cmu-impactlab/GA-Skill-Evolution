"""Evolution loop. Depends only on Generator / Evaluator / LLMClient protocols."""

from __future__ import annotations

import concurrent.futures
import random
import time
from datetime import datetime, timezone
from pathlib import Path

from .config import GAConfig
from .genome import discover_skill_specs, load_genome, write_genome
from .operators import (
    crossover,
    generate_population,
    mutation,
    tournament_selection,
)
from .persistence import (
    load_results_log,
    load_state,
    log_evaluation,
    save_state,
    write_report,
)
from .protocols import Evaluator, FitnessResult, Generator, Genome, LLMClient


def _zero_result() -> FitnessResult:
    return FitnessResult(scores={}, aggregated=0.0, course_dir=None)


def _evaluate_one(
    genome: Genome,
    *,
    gen: int,
    idx: int,
    output_path: Path,
    request: str,
    generator: Generator,
    evaluator: Evaluator,
) -> FitnessResult:
    ind_dir = output_path / f"gen_{gen:03d}" / f"ind_{idx:03d}"
    skills_root = ind_dir / "skills"
    write_genome(genome, skills_root)

    course_output = output_path / "courses" / f"gen_{gen:03d}" / f"ind_{idx:03d}"
    course_output.mkdir(parents=True, exist_ok=True)
    try:
        course_dir = generator.generate(genome, request, course_output)
    except Exception:
        return _zero_result()
    if course_dir is None:
        return _zero_result()
    course_path = Path(course_dir)
    if not course_path.exists():
        return _zero_result()
    try:
        return evaluator.evaluate(course_path)
    except Exception:
        return FitnessResult(scores={}, aggregated=0.0, course_dir=course_path)


def _state_payload(
    *,
    rng_seed: int,
    config: GAConfig,
    completed_generations: int,
    best_ever_gen: int,
    best_ever_score: float,
    best_ever_scores: dict[str, float],
) -> dict:
    return {
        "seed": rng_seed,
        "population_size": config.population_size,
        "mutation_rate": config.mutation_rate,
        "tournament_size": config.tournament_size,
        "generation_limit": config.generation_limit,
        "completed_generations": completed_generations,
        "best_ever_gen": best_ever_gen,
        "best_ever_score": best_ever_score,
        "best_ever_scores": {k: round(v, 4) for k, v in best_ever_scores.items()},
    }


def run_evolution(
    config: GAConfig,
    generator: Generator,
    evaluator: Evaluator,
    llm: LLMClient,
) -> Genome:
    """Run the GA. Returns the best-ever genome."""
    output_path = Path(config.output_dir)
    specs = discover_skill_specs(config.skills_dir)

    if config.resume and (output_path / "state.json").exists():
        state = load_state(output_path)
        rng_seed = int(state["seed"])
        rng = random.Random(rng_seed)
        completed = int(state["completed_generations"])
        best_ever_score = float(state.get("best_ever_score", -1.0))
        best_ever_scores = dict(state.get("best_ever_scores") or {})
        best_ever_gen = int(state.get("best_ever_gen", -1))
        last_gen_dir = output_path / f"gen_{completed - 1:03d}"
        population = [
            load_genome(last_gen_dir / f"ind_{i:03d}" / "skills", specs)
            for i in range(config.population_size)
        ]
        results_log = load_results_log(output_path)
        start_gen = completed
        best_ever: Genome | None = None
        best_ever_dir = output_path / "best_ever" / "skills"
        if best_ever_dir.is_dir():
            try:
                best_ever = load_genome(best_ever_dir, specs)
            except OSError:
                best_ever = None
    else:
        rng_seed = config.rng_seed if config.rng_seed is not None else random.randint(0, 999_999)
        rng = random.Random(rng_seed)
        output_path.mkdir(parents=True, exist_ok=True)
        population = generate_population(
            config.population_size,
            specs,
            llm,
            max_workers=config.max_workers,
        )
        best_ever = None
        best_ever_score = -1.0
        best_ever_scores = {}
        best_ever_gen = -1
        results_log = {}
        start_gen = 0
        save_state(
            output_path,
            _state_payload(
                rng_seed=rng_seed,
                config=config,
                completed_generations=0,
                best_ever_gen=-1,
                best_ever_score=-1.0,
                best_ever_scores={},
            ),
        )
        for i, genome in enumerate(population):
            write_genome(genome, output_path / "gen_000" / f"ind_{i:03d}" / "skills")

    for gen in range(start_gen, config.generation_limit):
        fitness_cache: dict[int, float] = {}
        fitness_scores: dict[int, dict[str, float]] = {}

        eval_jobs: dict[concurrent.futures.Future[FitnessResult], int] = {}
        with concurrent.futures.ThreadPoolExecutor(
            max_workers=config.population_size
        ) as pool:
            for i, genome in enumerate(population):
                cached = results_log.get((gen, i))
                if cached is not None:
                    avg = float(cached.get("avg", 0.0))
                    scores = dict(cached.get("scores") or {})
                    fitness_cache[i] = avg
                    fitness_scores[i] = scores
                    continue
                eval_jobs[
                    pool.submit(
                        _evaluate_one,
                        genome,
                        gen=gen,
                        idx=i,
                        output_path=output_path,
                        request=config.course_request,
                        generator=generator,
                        evaluator=evaluator,
                    )
                ] = i

            for future in concurrent.futures.as_completed(eval_jobs):
                i = eval_jobs[future]
                started = time.perf_counter()
                try:
                    result = future.result()
                except Exception:
                    result = _zero_result()
                elapsed = time.perf_counter() - started
                fitness_cache[i] = result.aggregated
                fitness_scores[i] = result.scores
                log_evaluation(
                    output_path,
                    gen=gen,
                    idx=i,
                    scores=result.scores,
                    aggregated=result.aggregated,
                    duration_s=elapsed,
                    course_dir=str(result.course_dir) if result.course_dir else None,
                )

        fittest_idx = max(range(len(population)), key=lambda i: fitness_cache.get(i, 0.0))
        fittest = population[fittest_idx]
        fittest_score = fitness_cache.get(fittest_idx, 0.0)
        fittest_vector = fitness_scores.get(fittest_idx, {})
        if fittest_score > best_ever_score:
            best_ever = fittest
            best_ever_score = fittest_score
            best_ever_scores = fittest_vector
            best_ever_gen = gen
            write_genome(best_ever, output_path / "best_ever" / "skills")

        new_population: list[Genome] = []
        while len(new_population) < config.population_size:
            parent1 = tournament_selection(
                population, config.tournament_size, fitness_cache, rng
            )
            parent2 = tournament_selection(
                population, config.tournament_size, fitness_cache, rng
            )
            child1, child2 = crossover(
                parent1, parent2, llm, max_workers=config.max_workers
            )
            child1 = mutation(
                child1, config.mutation_rate, llm, rng=rng, max_workers=config.max_workers
            )
            child2 = mutation(
                child2, config.mutation_rate, llm, rng=rng, max_workers=config.max_workers
            )
            new_population.extend([child1, child2])
        population = new_population[: config.population_size]

        gen_dir = output_path / f"gen_{gen:03d}"
        for i, genome in enumerate(population):
            write_genome(genome, gen_dir / f"ind_{i:03d}" / "skills")

        save_state(
            output_path,
            _state_payload(
                rng_seed=rng_seed,
                config=config,
                completed_generations=gen + 1,
                best_ever_gen=best_ever_gen,
                best_ever_score=best_ever_score,
                best_ever_scores=best_ever_scores,
            ),
        )

    if best_ever is None:
        best_ever = population[0]
    write_genome(best_ever, output_path / "best_ever" / "skills")
    write_report(
        output_path,
        {
            "best_ever_gen": best_ever_gen,
            "best_ever_score": best_ever_score,
            "best_ever_scores": {k: round(v, 4) for k, v in best_ever_scores.items()},
            "seed": rng_seed,
            "population_size": config.population_size,
            "generation_limit": config.generation_limit,
            "mutation_rate": config.mutation_rate,
            "finished_at": datetime.now(timezone.utc).isoformat(),
        },
    )
    return best_ever
