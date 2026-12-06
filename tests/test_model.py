"""Fast checks of the model's bookkeeping; no downloaded data needed."""

import json
from pathlib import Path

import numpy as np
import pytest

import bees

ROOT = Path(__file__).resolve().parents[1]
MODEL = json.loads((ROOT / "resource_model.json").read_text(encoding="utf-8"))


@pytest.mark.parametrize("scenario", ["low", "base", "high"])
def test_scenario_mixtures_sum_to_one(scenario):
    for code, mixture in bees.scenario_mixtures(MODEL, scenario).items():
        assert sum(mixture.values()) == pytest.approx(1, abs=1e-5), code
        assert all(name in MODEL["archetypes"] for name in mixture), code


def test_scenarios_order_residential_food():
    june = MODEL["months"].index("Jun")

    def june_nectar(scenario):
        mixture = bees.scenario_mixtures(MODEL, scenario)["22"]
        return bees.archetype_curves(MODEL, mixture, ["nectar", "pollen", "night_nectar"], 12)["nectar"][june]

    assert june_nectar("low") < june_nectar("base") < june_nectar("high")


def test_walk_survey_conversion(tmp_path):
    survey = {
        "lots_surveyed": 20,
        "lawns": {"no_flowers": 5, "some_flowers": 10, "lots_of_flowers": 5},
        "lots_with_flower_beds": 10,
    }
    path = tmp_path / "lawn_survey.json"
    path.write_text(json.dumps(survey))
    settings = bees.survey_lawn_scenario(MODEL, path)
    assert sum(settings["lawn_mix"].values()) == pytest.approx(1)
    assert settings["lawn_mix"]["lawn_slightly_weedy"] == pytest.approx(0.5)
    assert settings["garden_scale"] == pytest.approx(0.5 / MODEL["lawn_survey"]["base_bed_share"])


def test_example_survey_is_valid():
    settings = bees.survey_lawn_scenario(MODEL, ROOT / "lawn_survey.example.json")
    assert sum(settings["lawn_mix"].values()) == pytest.approx(1)


def test_foraging_access_preserves_uniform_food():
    mask = np.zeros((80, 80), dtype=bool)
    mask[10:70, 10:70] = True
    food = np.full(mask.shape, 0.2, dtype=np.float32)
    access = bees.foraging_access(food, mask, distance_m=100, cell_m=10)
    assert np.allclose(access[mask], 0.2, atol=1e-4)


def test_foraging_access_prefers_nearby_food():
    mask = np.ones((101, 101), dtype=bool)
    food = np.zeros(mask.shape, dtype=np.float32)
    food[50, 50] = 1.0
    access = bees.foraging_access(food, mask, distance_m=100, cell_m=10)
    assert access[50, 50] > access[50, 60] > access[50, 80] > 0


def test_month_span():
    months = MODEL["months"]
    assert bees.month_span(["Jun", "Jul", "Aug", "Oct"], months) == "Jun–Aug, Oct"
    assert bees.month_span([], months) == "none"


def test_agreement_covers_every_reported_scenario():
    line = 1.0
    # A walk survey below the guessed low scenario must not be hidden by low/high.
    values = {"low": [1.2, 0.5, 2.0], "high": [1.5, 0.8, 3.0], "survey": [0.9, 0.4, 2.5]}
    assert bees.classify_agreement(values, line) == ["depends", "desert", "enough"]
    # Without the survey, the same months look settled.
    del values["survey"]
    assert bees.classify_agreement(values, line) == ["enough", "desert", "enough"]


def _consistent_run():
    landscape = {"run_id": "L1"}
    resources = {"base": {"run_id": "R1", "landscape_run_id": "L1", "model_sha256": "M"}}
    analyses = {"food_deserts/base/nectar_jun":
                ("base", {"resource_run_id": "R1", "model_sha256": "M"})}
    return landscape, resources, analyses


def test_consistent_run_has_no_problems():
    assert bees.run_consistency_problems(*_consistent_run(), "M") == []


def test_mixed_runs_are_reported():
    landscape, resources, analyses = _consistent_run()
    landscape["run_id"] = "L2"                       # landscape rebuilt after resources
    analyses["food_deserts/base/nectar_jun"][1]["resource_run_id"] = "R0"  # stale analysis
    problems = bees.run_consistency_problems(landscape, resources, analyses, "M")
    assert any("different landscape run" in p for p in problems)
    assert any("older resources/base run" in p for p in problems)
    assert bees.run_consistency_problems(*_consistent_run(), "changed")  # model edited since


def test_outputs_without_provenance_are_rejected():
    problems = bees.run_consistency_problems({}, {"base": None}, {}, "M")
    assert len(problems) == 2


def test_survey_change_is_detected():
    landscape, resources, analyses = _consistent_run()
    resources["survey"] = {"run_id": "S1", "landscape_run_id": "L1", "model_sha256": "M",
                           "survey_sha256": "old"}
    problems = bees.run_consistency_problems(landscape, resources, analyses, "M", "new")
    assert problems == ["resources/survey was built from a different walk survey"]
