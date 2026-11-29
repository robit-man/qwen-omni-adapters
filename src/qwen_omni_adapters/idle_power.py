"""Battery-aware duty cycle for discretionary inference on EGG devices."""

from __future__ import annotations

import json
import math
import os
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

DEFAULT_BATTERY_STATE = Path("/run/egg-battery/status.json")


def battery_facts(path: Path | None = None) -> dict[str, Any]:
    source = path or Path(os.environ.get("EGG_BATTERY_STATE", DEFAULT_BATTERY_STATE))
    try:
        with source.open(encoding="utf-8") as stream:
            raw = json.loads(stream.read(4096))
    except (OSError, ValueError):
        return {"available": False, "reason": "battery service state unavailable"}
    if not isinstance(raw, dict) or raw.get("schema") != "robit.egg.battery.v1":
        return {"available": False, "reason": "battery service state invalid"}
    try:
        updated = float(raw["updated_at"])
        expires = float(raw.get("stale_after_seconds") or 15)
        if not math.isfinite(updated) or not math.isfinite(expires) or updated <= 0 or expires <= 0:
            raise ValueError
        age = time.time() - updated
    except (KeyError, TypeError, ValueError):
        return {"available": False, "reason": "battery service timestamp invalid"}
    if age < -5 or age > expires or raw.get("available") is not True:
        return {"available": False, "reason": "battery reading stale", "age_seconds": round(max(0, age), 1)}
    try:
        percentage = float(raw["percentage"])
        voltage = round(float(raw["voltage_v"]), 2)
        if not 0 <= percentage <= 100 or not math.isfinite(voltage):
            raise ValueError
    except (KeyError, TypeError, ValueError):
        return {"available": False, "reason": "battery reading incomplete"}
    return {
        "available": True,
        "percentage": percentage,
        "voltage_v": voltage,
        "charging": raw.get("charging") if isinstance(raw.get("charging"), bool) else None,
        "age_seconds": round(max(0, age), 1),
        "source": "EGG system battery service",
    }


class IdlePowerBudget:
    """Pace optional inference from elapsed work time and smoothed charge.

    The cooler interval is charged back after each actual attempt. Recovery
    immediately removes an obsolete wait when there is fresh battery power.
    """

    def __init__(
        self,
        path: Path | None = None,
        *,
        clock: Callable[[], float] = time.monotonic,
        read: Callable[[Path], dict[str, Any]] = battery_facts,
    ) -> None:
        self.path = path or Path(os.environ.get("EGG_BATTERY_STATE", DEFAULT_BATTERY_STATE))
        self.clock = clock
        self._read = read
        self._lock = threading.Lock()
        self._sampled_at: float | None = None
        self._last_good: float | None = None
        self._average: float | None = None
        self._duty = 1.0
        self._low_hold = False
        self._has_provider = bool(os.environ.get("EGG_BATTERY_STATE"))
        self._reading_available = False
        self._last_work_end = 0.0
        self._last_work_duration = 0.0

    def _update(self, now: float) -> None:
        if self._sampled_at is not None and now - self._sampled_at < 5:
            return
        self._sampled_at = now
        self._has_provider = self._has_provider or self.path.exists()
        if not self._has_provider:
            return
        facts = self._read(self.path)
        self._reading_available = bool(facts["available"])
        if not self._reading_available:
            self._duty = 0.0
            return
        percentage = facts["percentage"]
        if self._average is None or self._last_good is None or now - self._last_good > 180:
            self._average = percentage
        else:
            weight = -math.expm1(-(now - self._last_good) / 180)
            self._average += weight * (percentage - self._average)
        self._last_good = now

        if self._average < 50:
            self._low_hold = True
        elif self._average >= 52:
            self._low_hold = False
        if self._low_hold:
            self._duty = 0.0
        elif self._average < 70:
            self._duty = 0.10 + 0.70 * ((self._average - 50) / 20)
        else:
            self._duty = min(1.0, 0.80 + 0.10 * (self._average - 70))

    def _remaining(self, now: float) -> float:
        if self._duty == 0:
            return math.inf
        return max(0.0, self._last_work_end + self._last_work_duration * (1 / self._duty - 1) - now)

    def can_start(self) -> bool:
        with self._lock:
            now = self.clock()
            self._update(now)
            return self._remaining(now) == 0

    def should_suspend(self) -> bool:
        with self._lock:
            self._update(self.clock())
            return self._duty == 0

    def record_work(self, started_at: float) -> None:
        with self._lock:
            now = self.clock()
            self._last_work_end = now
            self._last_work_duration = max(0.0, now - started_at)

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            now = self.clock()
            self._update(now)
            wait = self._remaining(now)
            return {
                "battery_aware": self._has_provider,
                "battery_reading_available": self._reading_available,
                "average_percentage": round(self._average, 1) if self._average is not None else None,
                "target_percentage": 70,
                "idle_inference_duty": round(self._duty, 3),
                "cooldown_seconds": round(wait, 1) if math.isfinite(wait) else None,
            }
