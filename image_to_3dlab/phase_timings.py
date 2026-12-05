"""Record measured durations in step logs and recover them for job results."""

import json
import math

PREFIX = "Phase times (s): "


def timing_line(seconds: dict[str, float]) -> str:
    return PREFIX + json.dumps({phase: round(value, 3) for phase, value in seconds.items()})


def phase_seconds(log: str) -> dict[str, float]:
    """Read timing summaries, keeping the latest value reported for each phase."""
    seconds = {}
    for line in log.splitlines():
        if not line.startswith(PREFIX):
            continue
        try:
            values = json.loads(line[len(PREFIX):])
        except ValueError:
            continue
        if not isinstance(values, dict):
            continue
        seconds.update({
            phase: value for phase, value in values.items()
            if (type(value) is int and value >= 0)
            or (type(value) is float and math.isfinite(value) and value >= 0)
        })
    return seconds
