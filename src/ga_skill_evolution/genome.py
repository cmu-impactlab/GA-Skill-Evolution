"""Discover, serialize, and restore SKILL.md genomes."""

from __future__ import annotations

from pathlib import Path

from .protocols import Genome


def discover_skill_specs(skills_dir: Path) -> list[tuple[str, str]]:
    """Return (relative_path, contents) for every SKILL.md under ``skills_dir``."""
    skills_dir = Path(skills_dir)
    if not skills_dir.is_dir():
        raise FileNotFoundError(f"Skills directory not found: {skills_dir}")
    specs: list[tuple[str, str]] = []
    for skill_md in sorted(skills_dir.rglob("SKILL.md")):
        rel = skill_md.relative_to(skills_dir).as_posix()
        specs.append((rel, skill_md.read_text(encoding="utf-8")))
    if not specs:
        raise FileNotFoundError(f"No SKILL.md files found under {skills_dir}")
    return specs


def genome_from_texts(specs: list[tuple[str, str]], texts: list[str]) -> Genome:
    if len(texts) != len(specs):
        raise ValueError(
            f"Genome length {len(texts)} does not match skill count {len(specs)}"
        )
    return Genome(files=[(rel, text) for (rel, _), text in zip(specs, texts)])


def write_genome(genome: Genome, target_dir: Path) -> Path:
    """Write genome files under ``target_dir`` (typically a skills/ tree)."""
    target_dir = Path(target_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    for rel, text in genome.files:
        dest = target_dir / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(text, encoding="utf-8")
    return target_dir


def load_genome(source_dir: Path, specs: list[tuple[str, str]]) -> Genome:
    """Rebuild a genome from a saved skills directory using ``specs`` order."""
    files: list[tuple[str, str]] = []
    for rel, _ in specs:
        skill_file = Path(source_dir) / rel
        files.append((rel, skill_file.read_text(encoding="utf-8")))
    return Genome(files=files)
