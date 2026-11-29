from __future__ import annotations

import json
import time
from pathlib import Path

from qwen_omni_adapters.idle_power import IdlePowerBudget, battery_facts


def test_battery_average_controls_pacing_and_recovery(tmp_path: Path) -> None:
    source = tmp_path / "battery.json"
    source.touch()
    now = 100.0
    percentage = 49.0
    available = True

    def read(_path: Path):
        return {"available": available, "percentage": percentage}

    budget = IdlePowerBudget(source, clock=lambda: now, read=read)
    assert not budget.can_start()
    assert budget.should_suspend()
    assert budget.snapshot()["average_percentage"] == 49
    percentage = 75
    now += 5
    assert not budget.can_start()
    now += 175
    assert budget.can_start()
    assert 0.5 < budget.snapshot()["idle_inference_duty"] < 0.8
    budget.record_work(now - 40)
    assert not budget.can_start()
    now += 75
    assert budget.can_start()
    now += 180
    assert budget.snapshot()["idle_inference_duty"] == 1
    available = False
    now += 6
    assert budget.should_suspend()
    assert not budget.snapshot()["battery_reading_available"]


def test_no_battery_source_keeps_existing_idle_admission(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.delenv("EGG_BATTERY_STATE", raising=False)
    budget = IdlePowerBudget(tmp_path / "missing")
    assert budget.can_start()
    assert not budget.snapshot()["battery_aware"]


def test_battery_reader_requires_fresh_bounded_readings(tmp_path: Path) -> None:
    state = tmp_path / "status"
    payload = {"schema": "robit.egg.battery.v1", "available": True, "percentage": 53,
               "voltage_v": 25.8, "updated_at": time.time(), "stale_after_seconds": 15}
    state.write_text(json.dumps(payload))
    assert battery_facts(state)["percentage"] == 53
    for incompatible in ({"updated_at": time.time() - 60}, {"updated_at": float("nan")}, {"percentage": 101}):
        state.write_text(json.dumps({**payload, **incompatible}))
        assert not battery_facts(state)["available"]
