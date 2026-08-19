"""LLM-based create / crossover / mutation and tournament selection."""

from __future__ import annotations

import concurrent.futures
import random
from typing import Sequence

from .protocols import Genome, LLMClient


def create_individual(
    baseline: list[tuple[str, str]],
    llm: LLMClient,
    *,
    max_workers: int = 10,
) -> Genome:
    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as pool:
        futures = [
            pool.submit(
                llm.complete,
                (
                    "Create a variant of this skill definition. Keep the --- YAML "
                    "frontmatter (name, description) intact or adjust it minimally "
                    "to match changes. Return the full file including frontmatter."
                    f"\n\n{skillmd}"
                ),
            )
            for _, skillmd in baseline
        ]
        texts = [future.result() for future in futures]
    return Genome(files=[(rel, text) for (rel, _), text in zip(baseline, texts)])


def generate_population(
    n: int,
    baseline: list[tuple[str, str]],
    llm: LLMClient,
    *,
    max_workers: int = 10,
) -> list[Genome]:
    with concurrent.futures.ThreadPoolExecutor(max_workers=n) as pool:
        futures = [
            pool.submit(create_individual, baseline, llm, max_workers=max_workers)
            for _ in range(n)
        ]
        return [future.result() for future in futures]


def crossover(
    parent1: Genome,
    parent2: Genome,
    llm: LLMClient,
    *,
    max_workers: int = 10,
) -> tuple[Genome, Genome]:
    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as pool:
        futures = []
        for (_, x1_skill), (_, x2_skill) in zip(parent1.files, parent2.files):
            futures.append(
                pool.submit(
                    llm.complete,
                    (
                        "Merge the following two skills, with a tendency toward the "
                        "first skill. Keep --- YAML frontmatter (name, description). "
                        "Return the full file including frontmatter.\n\n"
                        f"First skill: {x1_skill}\n\nSecond skill: {x2_skill}"
                    ),
                    temperature=0.8,
                    max_tokens=800,
                )
            )
            futures.append(
                pool.submit(
                    llm.complete,
                    (
                        "Merge the following two skills, with a tendency toward the "
                        "second skill. Keep --- YAML frontmatter (name, description). "
                        "Return the full file including frontmatter.\n\n"
                        f"First skill: {x1_skill}\n\nSecond skill: {x2_skill}"
                    ),
                    temperature=0.8,
                    max_tokens=800,
                )
            )
        results = [future.result() for future in futures]
    y1_texts = results[0::2]
    y2_texts = results[1::2]
    rels = [rel for rel, _ in parent1.files]
    child1 = Genome(files=list(zip(rels, y1_texts)))
    child2 = Genome(files=list(zip(rels, y2_texts)))
    return child1, child2


def mutation(
    genome: Genome,
    rate: float,
    llm: LLMClient,
    *,
    rng: random.Random,
    max_workers: int = 10,
) -> Genome:
    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as pool:
        pending: list[tuple[int, concurrent.futures.Future[str] | None]] = []
        for i, (_, skill) in enumerate(genome.files):
            if rng.random() > rate:
                pending.append((i, None))
            else:
                pending.append((
                    i,
                    pool.submit(
                        llm.complete,
                        (
                            "Replace existing ideas in this skill with novel ideas. "
                            "Keep --- YAML frontmatter (name, description). "
                            f"Return the full file including frontmatter.\n\n{skill}"
                        ),
                        temperature=1.2,
                        max_tokens=800,
                    ),
                ))
        texts = list(genome.texts)
        for i, future in pending:
            if future is not None:
                texts[i] = future.result()
    rels = [rel for rel, _ in genome.files]
    return Genome(files=list(zip(rels, texts)))


def tournament_selection(
    population: Sequence[Genome],
    tournament_size: int,
    fitness_cache: dict[int, float],
    rng: random.Random,
) -> Genome:
    contestants = rng.sample(range(len(population)), tournament_size)
    best_idx = max(contestants, key=lambda i: fitness_cache.get(i, 0.0))
    return population[best_idx]
