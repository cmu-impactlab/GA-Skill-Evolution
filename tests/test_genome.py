from pathlib import Path

from ga_skill_evolution.genome import (
    discover_skill_specs,
    genome_from_texts,
    load_genome,
    write_genome,
)
from ga_skill_evolution.protocols import Genome


def test_discover_and_roundtrip(tmp_path: Path):
    (tmp_path / "tone" / "mentor").mkdir(parents=True)
    skill = tmp_path / "tone" / "mentor" / "SKILL.md"
    skill.write_text("# Mentor\nBe kind.\n", encoding="utf-8")

    specs = discover_skill_specs(tmp_path)
    assert specs == [("tone/mentor/SKILL.md", "# Mentor\nBe kind.\n")]

    genome = genome_from_texts(specs, ["# Mentor\nBe curious.\n"])
    out = tmp_path / "out"
    write_genome(genome, out)
    loaded = load_genome(out, specs)
    assert loaded == Genome(files=[("tone/mentor/SKILL.md", "# Mentor\nBe curious.\n")])
