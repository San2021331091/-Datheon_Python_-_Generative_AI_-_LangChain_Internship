from __future__ import annotations

from pathlib import Path
from typing import Any

from langchain_core.messages import AIMessage

from agent import ResearchAgent
from config import Settings


class FakeModel:
    def __init__(self, responses: list[AIMessage]) -> None:
        self.responses = responses

    def bind_tools(self, _tools: list[Any]) -> "FakeModel":
        return self

    def invoke(self, _messages: list[Any]) -> AIMessage:
        return self.responses.pop(0)


def test_agent_executes_tool_and_returns_final_answer(tmp_path: Path) -> None:
    sample = tmp_path / "sample.txt"
    sample.write_text("The meeting starts at 9.", encoding="utf-8")
    settings = Settings(
        openai_api_key="not-used-in-test",
        model_name="test-model",
        workspace_dir=tmp_path,
        max_agent_iterations=3,
        max_file_bytes=1_000,
    )
    model = FakeModel(
        [
            AIMessage(
                content="This private intermediate reasoning must not appear in the trace.",
                tool_calls=[
                    {
                        "name": "calculator",
                        "args": {"expression": "125 * 8"},
                        "id": "call-1",
                        "type": "tool_call",
                    },
                    {
                        "name": "read_local_file",
                        "args": {"path": "sample.txt"},
                        "id": "call-2",
                        "type": "tool_call",
                    },
                ],
            ),
            AIMessage(content="125 × 8 = 1,000. The meeting starts at 9."),
        ]
    )
    trace: list[str] = []
    agent = ResearchAgent(settings, model)  # type: ignore[arg-type]

    answer = agent.run("Calculate 125 times 8 and read sample.txt.", trace.append)

    assert answer == "125 × 8 = 1,000. The meeting starts at 9."
    assert any("Action: calculator" in line for line in trace)
    assert any("Observation:\n1000" in line for line in trace)
    assert any("Action: read_local_file" in line for line in trace)
    assert all("private intermediate reasoning" not in line for line in trace)
    assert trace[-1].startswith("Result: ")


def test_agent_stops_at_iteration_limit(tmp_path: Path) -> None:
    settings = Settings(
        openai_api_key="not-used-in-test",
        model_name="test-model",
        workspace_dir=tmp_path,
        max_agent_iterations=1,
        max_file_bytes=1_000,
    )
    model = FakeModel(
        [
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "calculator",
                        "args": {"expression": "2 + 2"},
                        "id": "call-1",
                        "type": "tool_call",
                    }
                ],
            )
        ]
    )
    trace: list[str] = []
    agent = ResearchAgent(settings, model)  # type: ignore[arg-type]

    answer = agent.run("What is 2 + 2?", trace.append)

    assert "maximum agent iteration limit" in answer
    assert trace[-1].startswith("Result: ")
