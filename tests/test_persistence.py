from pathlib import Path

from ga_skill_evolution.persistence import (
    load_results_log,
    load_state,
    log_evaluation,
    save_state,
)


def test_state_and_results_roundtrip(tmp_path: Path):
    save_state(tmp_path, {"seed": 7, "completed_generations": 1})
    assert load_state(tmp_path)["seed"] == 7

    log_evaluation(
        tmp_path,
        gen=0,
        idx=1,
        scores={"fitness-readability": 0.5},
        aggregated=0.5,
        duration_s=1.25,
        course_dir="/tmp/course",
    )
    results = load_results_log(tmp_path)
    assert results[(0, 1)]["avg"] == 0.5
    assert results[(0, 1)]["scores"]["fitness-readability"] == 0.5
