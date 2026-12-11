"""
Модуль логування траєкторії виконання ReAct-агента.

"""

import json
import time
from datetime import datetime, timezone
from typing import Any


class TrajectoryLogger:
    """Логер кроків виконання агента з експортом у JSON."""

    def __init__(self) -> None:
        self._start_monotonic: float = time.monotonic()
        self.trajectory: list[dict[str, Any]] = []

    def reset(self) -> None:
        """Очищає накопичену траєкторію та скидає таймер запуску."""
        self._start_monotonic = time.monotonic()
        self.trajectory = []

    @staticmethod
    def _truncate(value: Any, limit: int = 500) -> str:
        """Перетворює значення у рядок та обрізає до limit символів."""
        text = str(value)
        if len(text) > limit:
            return text[:limit]
        return text

    def log_step(
        self,
        step: int,
        node: str,
        input_data: Any,
        output_data: Any,
        tool_calls: list[dict[str, Any]] | None = None,
        elapsed_ms: float | None = None,
    ) -> dict[str, Any]:
        """Додає запис про виконаний крок до траєкторії."""
        if elapsed_ms is None:
            elapsed_ms = round((time.monotonic() - self._start_monotonic) * 1000, 2)

        entry = {
            "step": step,
            "node": node,
            "input": self._truncate(input_data, 500),
            "output": self._truncate(output_data, 500),
            "tool_calls": tool_calls or [],
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "elapsed_ms": round(elapsed_ms, 2),
        }
        self.trajectory.append(entry)
        return entry

    def save(self, filepath: str = "trajectory.json") -> None:
        """Зберігає траєкторію виконання у JSON-файл."""
        total_time_ms = round((time.monotonic() - self._start_monotonic) * 1000, 2)
        payload = {
            "total_steps": len(self.trajectory),
            "total_time_ms": total_time_ms,
            "trajectory": self.trajectory,
        }
        with open(filepath, "w", encoding="utf-8") as file:
            json.dump(payload, file, ensure_ascii=False, indent=2)
