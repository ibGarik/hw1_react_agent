"""
Модуль ReAct-агента у LangGraph для кулінарного AI-асистента
«Що приготувати з продуктів на фото».
"""

import operator
import os
import time
from typing import Annotated, Any, Optional, TypedDict

from dotenv import load_dotenv
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage

load_dotenv()
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.graph import END, START, StateGraph
from langgraph.prebuilt import ToolNode
from pydantic import BaseModel, Field

from logger import TrajectoryLogger
from safety import (
    MAX_STEPS,
    TIMEOUT_SECONDS,
    LoopDetector,
    check_max_steps,
    check_timeout,
)
from tools import ALL_TOOLS


SYSTEM_PROMPT = """Ти — кулінарний AI-асистент «Що приготувати з продуктів на фото».
Твоє завдання — допомагати користувачам українською мовою:
1. Розпізнавати продукти за назвою фотографії через інструмент `recognize_ingredients_from_photo`.
2. Шукати відповідні рецепти через `search_recipes_by_ingredients`.
3. Перевіряти страви на алергени та дієтичні обмеження через `check_allergens_and_diet`.
4. Розраховувати калорійність і БЖВ через `calculate_dish_nutrition`.

Правила роботи:
- Відповідай виключно українською мовою.
- Використовуй інструменти лише тоді, коли це потрібно для виконання запиту.
- Якщо користувач поставив загальне кулінарне питання (наприклад, про температуру випікання), відповідай одразу без виклику інструментів.
- Якщо інструмент повернув помилку валідації (наприклад, непідтримуваний формат файлу), чітко поясни користувачу причину помилки та які формати підтримуються.
- Не вигадуй продукти чи рецепти, яких не було у відповідях інструментів.
"""


class AgentResponse(BaseModel):
    """Структурована фінальна відповідь кулінарного агента."""

    answer: str = Field(description="Фінальна відповідь користувачу українською мовою")
    confidence: float = Field(description="Впевненість у відповіді від 0.0 до 1.0")
    sources: list[str] = Field(
        description="Список використаних інструментів або джерел даних"
    )


class AgentState(TypedDict):
    """Стан графа ReAct-агента."""

    messages: Annotated[list, operator.add]
    step_count: int
    final_response: Optional[AgentResponse]


def create_cooking_agent(
    logger: TrajectoryLogger | None = None,
    max_steps: int = MAX_STEPS,
    timeout_seconds: float = TIMEOUT_SECONDS,
):
    """Створює та компілює StateGraph для кулінарного ReAct-агента."""
    active_logger = logger if logger is not None else TrajectoryLogger()
    llm = ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite")
    llm_with_tools = llm.bind_tools(ALL_TOOLS)
    structured_llm = llm.with_structured_output(AgentResponse)
    tool_node = ToolNode(ALL_TOOLS, handle_tool_errors=True)

    loop_detector = LoopDetector(max_repeats=3)
    run_start_time = time.monotonic()

    def agent_node(state: AgentState) -> dict[str, Any]:
        nonlocal run_start_time
        current_step = state.get("step_count", 0)
        if current_step == 0:
            loop_detector.reset()
            run_start_time = time.monotonic()

        step_start = time.monotonic()
        messages = state["messages"]
        last_input = messages[-1].content if messages else ""
        if isinstance(last_input, list):
            last_input = " ".join(
                block.get("text", "") if isinstance(block, dict) else str(block)
                for block in last_input
            )

        # Перевірка ліміту кроків
        if check_max_steps(current_step, max_steps):
            partial_text = (
                f"Досягнуто максимальну кількість кроків ({max_steps}). "
                "Надаю часткову відповідь на основі вже отриманої інформації."
            )
            active_logger.log_step(
                step=current_step + 1,
                node="agent",
                input_data=last_input,
                output_data=partial_text,
                tool_calls=[],
                elapsed_ms=(time.monotonic() - step_start) * 1000,
            )
            return {
                "messages": [AIMessage(content=partial_text)],
                "step_count": current_step + 1,
            }

        # Перевірка тайм-ауту
        if check_timeout(run_start_time, timeout_seconds):
            partial_text = (
                f"Перевищено ліміт часу виконання ({timeout_seconds} с). "
                "Надаю часткову відповідь на основі вже зібраних даних."
            )
            active_logger.log_step(
                step=current_step + 1,
                node="agent",
                input_data=last_input,
                output_data=partial_text,
                tool_calls=[],
                elapsed_ms=(time.monotonic() - step_start) * 1000,
            )
            return {
                "messages": [AIMessage(content=partial_text)],
                "step_count": current_step + 1,
            }

        full_messages = [SystemMessage(content=SYSTEM_PROMPT), *messages]
        response = llm_with_tools.invoke(full_messages)

        raw_tool_calls = getattr(response, "tool_calls", None) or []
        logged_tool_calls = [
            {"name": tc["name"], "args": tc.get("args", {})} for tc in raw_tool_calls
        ]

        # Перевірка на зациклення однакових викликів
        for tc in raw_tool_calls:
            if loop_detector.check(tc["name"], tc.get("args", {})):
                loop_text = (
                    f"Виявлено зациклення виклику інструмента '{tc['name']}' "
                    "(3+ рази поспіль з однаковими параметрами). "
                    "Зупиняю цикл і надаю часткову відповідь."
                )
                active_logger.log_step(
                    step=current_step + 1,
                    node="agent",
                    input_data=last_input,
                    output_data=loop_text,
                    tool_calls=logged_tool_calls,
                    elapsed_ms=(time.monotonic() - step_start) * 1000,
                )
                return {
                    "messages": [AIMessage(content=loop_text)],
                    "step_count": current_step + 1,
                }

        raw_content = response.content
        if isinstance(raw_content, list):
            raw_content = " ".join(
                block.get("text", "") if isinstance(block, dict) else str(block)
                for block in raw_content
            ).strip()
        output_preview = raw_content or f"Виклик інструментів: {logged_tool_calls}"
        active_logger.log_step(
            step=current_step + 1,
            node="agent",
            input_data=last_input,
            output_data=output_preview,
            tool_calls=logged_tool_calls,
            elapsed_ms=(time.monotonic() - step_start) * 1000,
        )
        return {
            "messages": [response],
            "step_count": current_step + 1,
        }

    def tools_node(state: AgentState) -> dict[str, Any]:
        step_start = time.monotonic()
        current_step = state.get("step_count", 0)
        last_msg = state["messages"][-1]
        raw_tool_calls = getattr(last_msg, "tool_calls", None) or []
        logged_tool_calls = [
            {"name": tc["name"], "args": tc.get("args", {})} for tc in raw_tool_calls
        ]

        result = tool_node.invoke(state)
        tool_messages = result.get("messages", [])
        outputs_text = " | ".join(
            f"{getattr(msg, 'name', 'tool')}: {msg.content}" for msg in tool_messages
        )

        active_logger.log_step(
            step=current_step,
            node="tools",
            input_data=logged_tool_calls,
            output_data=outputs_text,
            tool_calls=logged_tool_calls,
            elapsed_ms=(time.monotonic() - step_start) * 1000,
        )
        return result

    def formatter_node(state: AgentState) -> dict[str, Any]:
        step_start = time.monotonic()
        current_step = state.get("step_count", 0)

        used_tools: list[str] = []
        for msg in state["messages"]:
            if isinstance(msg, ToolMessage) and getattr(msg, "name", None):
                if msg.name not in used_tools:
                    used_tools.append(msg.name)

        formatter_prompt = HumanMessage(
            content=(
                "На основі наведеного вище діалогу та результатів інструментів "
                "сформуй фінальну структуровану відповідь українською мовою.\n"
                "Поле `answer` має містити повну, зрозумілу та корисну відповідь користувачу.\n"
                "Поле `confidence` — оцінка впевненості від 0.0 до 1.0.\n"
                f"Поле `sources` — список використаних інструментів або джерел даних "
                f"(використані інструменти в цій сесії: {used_tools or ['загальні кулінарні знання']})."
            )
        )
        structured = structured_llm.invoke([*state["messages"], formatter_prompt])

        active_logger.log_step(
            step=current_step,
            node="formatter",
            input_data=state["messages"][-1].content if state["messages"] else "",
            output_data=structured.model_dump_json(),
            tool_calls=[],
            elapsed_ms=(time.monotonic() - step_start) * 1000,
        )
        return {"final_response": structured}

    def should_continue(state: AgentState) -> str:
        last_message = state["messages"][-1]
        if getattr(last_message, "tool_calls", None):
            return "tools"
        return "formatter"

    graph = StateGraph(AgentState)
    graph.add_node("agent", agent_node)
    graph.add_node("tools", tools_node)
    graph.add_node("formatter", formatter_node)

    graph.add_edge(START, "agent")
    graph.add_conditional_edges(
        "agent",
        should_continue,
        {"tools": "tools", "formatter": "formatter"},
    )
    graph.add_edge("tools", "agent")
    graph.add_edge("formatter", END)

    return graph.compile()


def run_agent_query(
    query: str,
    logger: TrajectoryLogger | None = None,
) -> dict[str, Any]:
    """Запускає агента для одного запиту та повертає результат і метадані."""
    active_logger = logger if logger is not None else TrajectoryLogger()
    active_logger.reset()
    app = create_cooking_agent(logger=active_logger)

    start = time.monotonic()
    final_state = app.invoke(
        {
            "messages": [HumanMessage(content=query)],
            "step_count": 0,
            "final_response": None,
        }
    )
    elapsed_ms = round((time.monotonic() - start) * 1000, 2)

    tool_calls_history: list[str] = []
    for msg in final_state.get("messages", []):
        for tc in getattr(msg, "tool_calls", None) or []:
            tool_calls_history.append(tc["name"])

    return {
        "final_response": final_state.get("final_response"),
        "step_count": final_state.get("step_count", 0),
        "tool_calls": tool_calls_history,
        "elapsed_ms": elapsed_ms,
        "logger": active_logger,
    }


if __name__ == "__main__":
    if not (os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY")):
        print(
            "Помилка: не знайдено змінну середовища GOOGLE_API_KEY або GEMINI_API_KEY.\n"
            "Задайте ключ перед запуском, наприклад: $env:GOOGLE_API_KEY='ваш_ключ'"
        )
        raise SystemExit(1)

    print("=== Демонстрація роботи кулінарного ReAct-агента ===\n")

    demo_queries = [
        "Що є на фото fridge_01.jpg і яку страву можна приготувати до 20 хвилин?",
        "При якій температурі та скільки часу запікати куряче філе в духовці?",
    ]

    demo_logger = TrajectoryLogger()
    for idx, q in enumerate(demo_queries, start=1):
        print(f"--- Приклад {idx} ---")
        print(f"Запит: {q}")
        result = run_agent_query(q, logger=demo_logger)
        resp: AgentResponse | None = result["final_response"]
        if resp is not None:
            print(f"Відповідь: {resp.answer}")
            print(f"Впевненість: {resp.confidence}")
            print(f"Джерела: {resp.sources}")
        print(
            f"Кроків: {result['step_count']}, "
            f"Інструменти: {result['tool_calls']}, "
            f"Час: {result['elapsed_ms']} мс\n"
        )

    demo_logger.save("trajectory.json")
    print("Фінальну траєкторію збережено у файл trajectory.json.")
