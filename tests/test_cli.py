from ga_skill_evolution.cli import build_parser, load_plugin
from ga_skill_evolution.plugins.stub import StubEvaluator, StubGenerator


def test_help_exits_zero():
    parser = build_parser()
    help_text = parser.format_help()
    assert "ga-evolve" in help_text
    assert "--generator" in help_text
    assert "--evaluator" in help_text
    assert "LearnPack" not in help_text


def test_load_stub_plugins():
    gen = load_plugin("ga_skill_evolution.plugins.stub:StubGenerator")
    ev = load_plugin("ga_skill_evolution.plugins.stub:StubEvaluator")
    assert isinstance(gen, StubGenerator)
    assert isinstance(ev, StubEvaluator)
