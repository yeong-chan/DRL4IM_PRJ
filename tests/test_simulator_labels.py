"""Display names of scenarios: the server and the page name a scenario alike, and every scenario has a name."""
import json
from pathlib import Path

from cbm.config import SCENARIOS
from simulator.labels import scenario_label

EXAMPLES = json.loads((Path(__file__).parent.parent / "simulator/web/tests/fixtures/labels.json").read_text(encoding="utf-8"))


def test_examples_shared_with_the_page():
    for key, label in EXAMPLES.items():
        assert scenario_label(key) == label, key


def test_every_scenario_has_its_own_display_name():
    labels = {name: scenario_label(name) for name in SCENARIOS}
    assert all(label != name and "_" not in label for name, label in labels.items())
    assert len(set(labels.values())) == len(labels)
