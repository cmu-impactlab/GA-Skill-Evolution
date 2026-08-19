"""CLI for ga-evolve. Plugins are loaded by import path; no product defaults."""

from __future__ import annotations

import argparse
import importlib
from datetime import datetime, timezone
from pathlib import Path

from .config import GAConfig
from .engine import run_evolution
from .llm import EnvLLMClient
from .protocols import LLMClient


def load_plugin(spec: str) -> object:
    """Load ``module.path:ClassName`` and instantiate it with no arguments."""
    if ":" not in spec:
        raise ValueError(f"Plugin spec must be module.path:ClassName, got {spec!r}")
    module_name, class_name = spec.split(":", 1)
    module = importlib.import_module(module_name)
    cls = getattr(module, class_name)
    return cls()


def _read_request(seed: Path | None, request: str | None) -> str:
    if request:
        return request
    if seed is None:
        raise SystemExit("Provide --seed PATH or --request TEXT")
    return Path(seed).read_text(encoding="utf-8")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="ga-evolve",
        description=(
            "Evolve SKILL.md genomes with a plug-in generator and evaluator. "
            "This CLI has no built-in course-generation product; pass import paths."
        ),
    )
    parser.add_argument(
        "--generator",
        required=True,
        help="Import path module.path:ClassName implementing Generator",
    )
    parser.add_argument(
        "--evaluator",
        required=True,
        help="Import path module.path:ClassName implementing Evaluator",
    )
    parser.add_argument("--seed", type=Path, default=None, help="Course request markdown file")
    parser.add_argument("--request", default=None, help="Inline course request (overrides --seed)")
    parser.add_argument(
        "--skills-dir",
        type=Path,
        default=Path("skills"),
        help="Baseline SKILL.md tree (default: ./skills)",
    )
    parser.add_argument("--population-size", type=int, default=6)
    parser.add_argument("--generation-limit", type=int, default=100)
    parser.add_argument("--tournament-size", type=int, default=2)
    parser.add_argument("--mutation-rate", type=float, default=0.1)
    parser.add_argument("--max-workers", type=int, default=10)
    parser.add_argument("--rng-seed", type=int, default=None)
    parser.add_argument("--resume", metavar="DIR", default=None)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Output directory (default: ga_output_<UTC timestamp>)",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    generator = load_plugin(args.generator)
    evaluator = load_plugin(args.evaluator)

    resume = bool(args.resume)
    output_dir = Path(args.resume) if resume else (
        args.output_dir
        if args.output_dir is not None
        else Path(f"ga_output_{datetime.now(timezone.utc).strftime('%Y%m%d%H%M%S')}")
    )
    course_request = _read_request(args.seed, args.request)

    config = GAConfig(
        course_request=course_request,
        skills_dir=args.skills_dir,
        output_dir=output_dir,
        population_size=args.population_size,
        generation_limit=args.generation_limit,
        tournament_size=args.tournament_size,
        mutation_rate=args.mutation_rate,
        max_workers=args.max_workers,
        rng_seed=args.rng_seed,
        resume=resume,
    )
    llm: LLMClient = EnvLLMClient()
    best = run_evolution(config, generator, evaluator, llm)
    print(f"Best-ever genome written to {output_dir / 'best_ever' / 'skills'}")
    print(f"Files: {[rel for rel, _ in best.files]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
