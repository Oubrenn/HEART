"""Detection-delay metrics for controlled changes."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Iterable, Sequence


@dataclass(frozen=True)
class DelayMetrics:
    mean_delay: float | None
    median_delay: float | None
    detection_rate: float
    false_alarms: int
    detected: int
    changes: int

    def as_dict(self) -> dict[str, float | int | None]:
        return asdict(self)


def detection_delays(
    change_times: Sequence[int] | Iterable[int],
    alarm_times: Sequence[int] | Iterable[int],
    *,
    tolerance: int | None = None,
) -> tuple[list[int], int]:
    changes = sorted(int(value) for value in change_times)
    alarms = sorted(int(value) for value in alarm_times)
    used: set[int] = set()
    delays: list[int] = []
    for change in changes:
        match = next(
            (
                index
                for index, alarm in enumerate(alarms)
                if index not in used
                and alarm >= change
                and (tolerance is None or alarm - change <= tolerance)
            ),
            None,
        )
        if match is not None:
            used.add(match)
            delays.append(alarms[match] - change)
    return delays, len(alarms) - len(used)


def compute_delay_metrics(
    change_times: Sequence[int] | Iterable[int],
    alarm_times: Sequence[int] | Iterable[int],
    *,
    tolerance: int | None = None,
) -> DelayMetrics:
    changes = list(change_times)
    delays, false_alarms = detection_delays(changes, alarm_times, tolerance=tolerance)
    ordered = sorted(delays)
    if ordered:
        middle = len(ordered) // 2
        median = (
            float(ordered[middle])
            if len(ordered) % 2
            else 0.5 * (ordered[middle - 1] + ordered[middle])
        )
        mean = sum(ordered) / len(ordered)
    else:
        mean = median = None
    return DelayMetrics(
        mean_delay=mean,
        median_delay=median,
        detection_rate=0.0 if not changes else len(delays) / len(changes),
        false_alarms=false_alarms,
        detected=len(delays),
        changes=len(changes),
    )


__all__ = ["DelayMetrics", "compute_delay_metrics", "detection_delays"]

