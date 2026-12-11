"""
Скрипт для автоматизованого тестування кулінарного ReAct-агента.

Запускає 5 тест-кейсів різної складності (TC-001 .. TC-005),
збирає метрики та зберігає результати у test_results.json і trajectory.json.
"""

import json
import os
from typing import Any

from dotenv import load_dotenv

load_dotenv()

from agent import AgentResponse, run_agent_query
from logger import TrajectoryLogger


TEST_CASES: list[dict[str, Any]] = [
    {
        "id": "TC-001",
        "complexity": "simple",
        "query": "Розпізнай, які продукти є на фото fridge_01.jpg.",
        "expected_tools": ["recognize_ingredients_from_photo"],
    },
    {
        "id": "TC-002",
        "complexity": "medium",
        "query": "Подивися, що є на фото fridge_01.jpg, і знайди рецепт страви, яку можна приготувати до 20 хвилин.",
        "expected_tools": [
            "recognize_ingredients_from_photo",
            "search_recipes_by_ingredients",
        ],
    },
    {
        "id": "TC-003",
        "complexity": "complex",
        "query": (
            "Розпізнай продукти на фото fridge_02.jpg, підбери відповідний рецепт, "
            "перевір його на відповідність дієті lactose_free та порахуй калорійність і БЖВ на 2 порції."
        ),
        "expected_tools": [
            "recognize_ingredients_from_photo",
            "search_recipes_by_ingredients",
            "check_allergens_and_diet",
            "calculate_dish_nutrition",
        ],
    },
    {
        "id": "TC-004",
        "complexity": "validation_edge",
        "query": "Розпізнай продукти на фото fridge_01.bmp та запропонуй рецепт.",
        "expected_tools": ["recognize_ingredients_from_photo"],
    },
    {
        "id": "TC-005",
        "complexity": "no_tool_needed",
        "query": "При якій температурі та скільки часу зазвичай запікають куряче філе в духовці?",
        "expected_tools": [],
    },
]


def run_all_tests() -> list[dict[str, Any]]:
    """Запускає всі тест-кейси та повертає список результатів."""
    results: list[dict[str, Any]] = []
    combined_logger = TrajectoryLogger()

    print("=== Запуск тестування кулінарного ReAct-агента ===\n")

    for tc in TEST_CASES:
        tc_id = tc["id"]
        complexity = tc["complexity"]
        query = tc["query"]
        print(f"[{tc_id}] ({complexity}) Запит: {query}")

        tc_logger = TrajectoryLogger()
        try:
            outcome = run_agent_query(query, logger=tc_logger)
            resp: AgentResponse | None = outcome["final_response"]
            answer_text = resp.answer if resp else ""
            confidence = resp.confidence if resp else 0.0
            sources = resp.sources if resp else []

            # Додаємо кроки цього тест-кейсу до загальної траєкторії
            combined_logger.trajectory.extend(tc_logger.trajectory)

            status = "passed" if resp is not None and bool(answer_text.strip()) else "failed"
            record = {
                "id": tc_id,
                "complexity": complexity,
                "query": query,
                "status": status,
                "step_count": outcome["step_count"],
                "tool_calls": outcome["tool_calls"],
                "tool_calls_count": len(outcome["tool_calls"]),
                "expected_tools": tc["expected_tools"],
                "elapsed_ms": outcome["elapsed_ms"],
                "confidence": confidence,
                "sources": sources,
                "answer_preview": answer_text[:300],
            }
            print(
                f"  Статус: {status} | Кроки: {record['step_count']} | "
                f"Tools ({record['tool_calls_count']}): {record['tool_calls']} | "
                f"Час: {record['elapsed_ms']} мс\n"
            )
        except Exception as exc:
            record = {
                "id": tc_id,
                "complexity": complexity,
                "query": query,
                "status": "error",
                "step_count": 0,
                "tool_calls": [],
                "tool_calls_count": 0,
                "expected_tools": tc["expected_tools"],
                "elapsed_ms": 0.0,
                "confidence": 0.0,
                "sources": [],
                "error": str(exc),
            }
            print(f"  Статус: error | Помилка: {exc}\n")

        results.append(record)

    with open("test_results.json", "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print("Результати тестування збережено у test_results.json.")

    combined_logger.save("trajectory.json")
    print("Фінальну траєкторію збережено у trajectory.json.")

    return results


if __name__ == "__main__":
    if not (os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY")):
        print(
            "Помилка: не знайдено змінну середовища GOOGLE_API_KEY або GEMINI_API_KEY.\n"
            "Задайте ключ перед запуском, наприклад: $env:GOOGLE_API_KEY='ваш_ключ'"
        )
        raise SystemExit(1)

    run_all_tests()
