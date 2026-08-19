from ga_skill_evolution.operators import crossover, mutation, tournament_selection
from ga_skill_evolution.protocols import Genome


class ScriptedLLM:
    def __init__(self, replies: list[str]) -> None:
        self.replies = list(replies)

    def complete(self, prompt: str, *, temperature: float = 1.0, max_tokens: int = 800) -> str:
        return self.replies.pop(0)


def test_crossover_and_mutation():
    g1 = Genome(files=[("a/SKILL.md", "alpha")])
    g2 = Genome(files=[("a/SKILL.md", "beta")])
    llm = ScriptedLLM(["child-a", "child-b", "mutated"])
    c1, c2 = crossover(g1, g2, llm, max_workers=1)
    assert c1.texts == ["child-a"]
    assert c2.texts == ["child-b"]

    class AlwaysMutate:
        def random(self) -> float:
            return 0.0

        def sample(self, population, k):
            return list(population)[:k]

    mutated = mutation(c1, rate=1.0, llm=llm, rng=AlwaysMutate(), max_workers=1)
    assert mutated.texts == ["mutated"]


def test_tournament_picks_higher_fitness():
    pop = [
        Genome(files=[("a/SKILL.md", "low")]),
        Genome(files=[("a/SKILL.md", "high")]),
    ]

    class SeqRng:
        def sample(self, population, k):
            return [0, 1]

    winner = tournament_selection(pop, 2, {0: 0.1, 1: 0.9}, SeqRng())
    assert winner.texts == ["high"]
