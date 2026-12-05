from __future__ import annotations

from fastapi.testclient import TestClient

from backend.main import app


class FakeAgent:
    def run(self, question: str, emit) -> str:
        emit("Action: calculator\nInput: {\"expression\": \"125 * 8\"}")
        emit("Observation:\n1000")
        return f"Computed an answer for: {question}"


def test_chat_endpoint_returns_answer_and_visible_trace(monkeypatch) -> None:
    monkeypatch.setattr("backend.main.get_agent", lambda: FakeAgent())

    response = TestClient(app).post(
        "/api/chat",
        json={"question": "What is 125 times 8?"},
    )

    assert response.status_code == 200
    assert response.json() == {
        "answer": "Computed an answer for: What is 125 times 8?",
        "trace": [
            'Action: calculator\nInput: {"expression": "125 * 8"}',
            "Observation:\n1000",
        ],
    }


def test_chat_endpoint_rejects_blank_question(monkeypatch) -> None:
    monkeypatch.setattr("backend.main.get_agent", lambda: FakeAgent())

    response = TestClient(app).post("/api/chat", json={"question": "   "})

    assert response.status_code == 422
