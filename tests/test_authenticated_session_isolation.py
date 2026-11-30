from fastapi.testclient import TestClient
import pytest

import src.api.main as api
from src.chat.schemas import ChatDomain, ChatResponse


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setenv("AI_DATA_KEY", "isolated-sync-key")
    monkeypatch.setattr(api, "_sessions", {})
    monkeypatch.setattr(api, "describe_chat_image", lambda *args: "사진")

    def answer(query, state):
        if query == "remember-anonymous":
            state.domain_states[ChatDomain.GUESTHOUSE] = {"marker": "anonymous"}
        marker = state.domain_states.get(ChatDomain.GUESTHOUSE, {}).get("marker", "none")
        return ChatResponse(marker, ChatDomain.GUESTHOUSE, 1), state

    monkeypatch.setattr(api, "answer_chat", answer)
    return TestClient(api.app)


def test_authenticated_session_never_enters_anonymous_cache(client):
    context = {"activeDomain": "guesthouse", "domainStates": {"guesthouse": {"marker": "private"}}}
    response = client.post("/chat", json={"message": "followup", "stateless": True, "context": context},
        headers={"X-AI-Data-Key": "isolated-sync-key"})
    assert response.status_code == 200
    session = response.json()["sessionId"]
    assert response.json()["answer"] == "private"
    assert session not in api._sessions
    anonymous = client.post("/chat", json={"message": "followup", "sessionId": session})
    assert anonymous.json()["answer"] == "none"


def test_authenticated_text_and_image_ignore_same_id_anonymous_state(client):
    client.post("/chat", json={"message": "remember-anonymous", "sessionId": "same-id"})
    context = {"domainStates": {"guesthouse": {"marker": "private"}}}
    response = client.post("/chat", json={"message": "followup", "sessionId": "same-id", "stateless": True, "context": context},
        headers={"X-AI-Data-Key": "isolated-sync-key"})
    assert response.json()["answer"] == "private"
    import json
    image = client.post("/chat/image", data={"message": "followup", "sessionId": "same-id", "stateless": "true", "context": json.dumps(context)},
        files={"image": ("test.jpg", b"\xff\xd8\xff\xe0test", "image/jpeg")}, headers={"X-AI-Data-Key": "isolated-sync-key"})
    assert image.status_code == 200
    assert image.json()["answer"] == "private"
    assert client.post("/chat", json={"message": "followup", "sessionId": "same-id"}).json()["answer"] == "anonymous"


def test_stateless_mode_requires_backend_key_for_text_and_image(client):
    assert client.post("/chat", json={"message": "followup", "stateless": True}).status_code == 401
    assert client.post("/chat/image", data={"message": "followup", "stateless": "true"},
        files={"image": ("test.jpg", b"\xff\xd8\xff\xe0test", "image/jpeg")}).status_code == 401
