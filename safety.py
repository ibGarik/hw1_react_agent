"""
Модуль захисних механізмів для ReAct-агента у LangGraph.

Реалізує:
- обмеження максимальної кількості кроків (MAX_STEPS);
- контроль тайм-ауту виконання через time.monotonic() (TIMEOUT_SECONDS);
- детектор зациклення однакових викликів інструментів (LoopDetector).
"""

import hashlib
import json
import time
from typing import Any


MAX_STEPS: int = 10
TIMEOUT_SECONDS: int = 90


class LoopDetector:
    """Детектор зациклення викликів інструментів.

    Відстежує послідовні повторення одного й того самого виклику інструмента
    з однаковими аргументами через хешування назви інструмента та відсортованих аргументів.
    """

    def __init__(self, max_repeats: int = 3) -> None:
        self.max_repeats = max_repeats
        self._last_signature: str | None = None
        self._repeat_count: int = 0

    def reset(self) -> None:
        """Скидає внутрішній стан детектора перед новим запуском агента."""
        self._last_signature = None
        self._repeat_count = 0

    @staticmethod
    def _make_signature(tool_name: str, args: dict[str, Any]) -> str:
        """Обчислює детермінований SHA-256 хеш для пари (tool_name, sorted args)."""
        payload = json.dumps(
            {"tool_name": tool_name, "args": args},
            sort_keys=True,
            ensure_ascii=False,
            default=str,
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def check(self, tool_name: str, args: dict[str, Any]) -> bool:
        """Перевіряє, чи повторився один і той самий виклик max_repeats+ разів поспіль.

        Повертає True, якщо виявлено зациклення, інакше False.
        """
        signature = self._make_signature(tool_name, args or {})
        if signature == self._last_signature:
            self._repeat_count += 1
        else:
            self._last_signature = signature
            self._repeat_count = 1
        return self._repeat_count >= self.max_repeats


def check_max_steps(step_count: int, max_steps: int = MAX_STEPS) -> bool:
    """Повертає True, якщо досягнуто або перевищено ліміт кроків."""
    return step_count >= max_steps


def check_timeout(
    start_monotonic: float, timeout_seconds: float = TIMEOUT_SECONDS
) -> bool:
    """Перевіряє перевищення тайм-ауту через time.monotonic()."""
    return (time.monotonic() - start_monotonic) >= timeout_seconds


# ==============================================================================
# Демонстрація спрацювання всіх трьох захисних механізмів
# ==============================================================================

if __name__ == "__main__":
    print("=== Демонстрація захисних механізмів (safety.py) ===\n")

    # 1. Демонстрація досягнення MAX_STEPS
    print(f"1) Перевірка ліміту кроків (MAX_STEPS = {MAX_STEPS}):")
    for step in range(1, MAX_STEPS + 2):
        exceeded = check_max_steps(step, MAX_STEPS)
        if exceeded:
            print(f"  [СТОП] Крок {step}: досягнуто ліміт MAX_STEPS={MAX_STEPS}.")
            break
    else:
        raise AssertionError("Ліміт кроків мав спрацювати!")

    # 2. Демонстрація досягнення TIMEOUT_SECONDS
    print("\n2) Перевірка тайм-ауту через time.monotonic():")
    demo_timeout = 0.2
    started = time.monotonic()
    time.sleep(0.25)
    is_timed_out = check_timeout(started, timeout_seconds=demo_timeout)
    elapsed = time.monotonic() - started
    print(
        f"  [СТОП] Пройшло {elapsed:.3f} с >= {demo_timeout} с -> спрацював тайм-аут: {is_timed_out}"
    )
    assert is_timed_out is True

    # 3. Демонстрація спрацювання LoopDetector
    print("\n3) Перевірка LoopDetector (max_repeats = 3):")
    detector = LoopDetector(max_repeats=3)
    calls = [
        ("recognize_ingredients_from_photo", {"photo_filename": "fridge_01.jpg"}),
        ("search_recipes_by_ingredients", {"ingredients": ["яйця", "молоко"], "max_cook_time_min": 20}),
        ("search_recipes_by_ingredients", {"max_cook_time_min": 20, "ingredients": ["яйця", "молоко"]}),
        ("search_recipes_by_ingredients", {"ingredients": ["яйця", "молоко"], "max_cook_time_min": 20}),
    ]
    loop_triggered = False
    for idx, (t_name, t_args) in enumerate(calls, start=1):
        detected = detector.check(t_name, t_args)
        print(f"  Виклик #{idx}: {t_name}({t_args}) -> зациклення={detected}")
        if detected:
            loop_triggered = True
            print("  [СТОП] LoopDetector виявив 3 однакові виклики поспіль!")
            break
    assert loop_triggered is True

    print("\nУсі 3 захисні механізми успішно продемонстровані!")
