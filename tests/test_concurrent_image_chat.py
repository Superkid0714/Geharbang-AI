import asyncio
import time

import httpx

import src.api.main as api
from src.chat.schemas import ChatDomain, ChatResponse


def test_image_inference_keeps_health_responsive_and_busy_retry_safe(monkeypatch):
    for name in ("is_guesthouse_index_ready", "is_staff_index_ready", "has_service_guide_index", "has_jeju_travel_index"):
        monkeypatch.setattr(api, name, lambda: True)
    def describe(*args):
        time.sleep(7)
        return "격리 테스트 이미지"

    monkeypatch.setattr(api, "describe_chat_image", describe)
    monkeypatch.setattr(api, "answer_chat", lambda query, state: (
        ChatResponse("테스트 답변", ChatDomain.GUESTHOUSE, 1), state))

    async def run():
        sessions = []
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=api.app), base_url="http://test") as client:
            started = time.monotonic()
            image = asyncio.create_task(client.post("/chat/image", data={"message": "사진 질문"},
                files={"image": ("test.jpg", b"\xff\xd8\xff\xe0test", "image/jpeg")}))
            await asyncio.sleep(0.2)
            health = await client.get("/health")
            assert health.status_code == 200
            assert time.monotonic() - started < 1.5
            assert not image.done()
            busy = await client.post("/chat", json={"message": "후속 질문"})
            assert busy.status_code == 503
            assert busy.headers["retry-after"] == "5"
            assert busy.json()["detail"]["code"] == "AI_BUSY"
            assert busy.json()["detail"]["retryAfterSeconds"] == 5
            response = await image
            assert response.status_code == 200
            sessions.append(response.json()["sessionId"])
            recovered = await client.post("/chat", json={"message": "재시도"})
            assert recovered.status_code == 200
            sessions.append(recovered.json()["sessionId"])
            for session in sessions:
                await client.delete(f"/chat/{session}")

    asyncio.run(run())
