"""Append-only JSONL experiment logger."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterable


class ExperimentLogger:
    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def log(self, record: dict[str, Any]) -> None:
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, sort_keys=True, ensure_ascii=True) + "\n")

    def read(self) -> list[dict[str, Any]]:
        if not self.path.exists():
            return []
        with self.path.open("r", encoding="utf-8") as handle:
            return [json.loads(line) for line in handle if line.strip()]

    def extend(self, records: Iterable[dict[str, Any]]) -> None:
        for record in records:
            self.log(record)


__all__ = ["ExperimentLogger"]

