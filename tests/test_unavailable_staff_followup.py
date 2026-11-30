from urllib.error import HTTPError
from unittest.mock import patch
import pytest
from fastapi.testclient import TestClient
from src.api.main import app
from src.chat.schemas import ChatDomain, RouteDecision
from src.staff_steps.data_loader import StaffRecruitmentUnavailable, load_staff_recruitment
from src.staff_steps.recommender import answer_staff_chat


def test_only_not_found_is_an_unavailable_posting():
    with patch.dict("os.environ", {"AI_DATA_KEY": "test-key"}), \
         patch("src.staff_steps.data_loader.urlopen", side_effect=HTTPError("http://test",404,"Not Found",{},None)):
        with pytest.raises(StaffRecruitmentUnavailable):
            load_staff_recruitment(1)
    for status in [401, 403, 500, 503]:
        with patch.dict("os.environ", {"AI_DATA_KEY": "test-key"}), \
             patch("src.staff_steps.data_loader.urlopen", side_effect=HTTPError("http://test",status,"failure",{},None)):
            with pytest.raises(RuntimeError) as caught:
                load_staff_recruitment(1)
            assert not isinstance(caught.value, StaffRecruitmentUnavailable)


def test_unavailable_followup_never_generates_from_stale_content():
    with patch("src.staff_steps.recommender.load_staff_recruitment", side_effect=StaffRecruitmentUnavailable), \
         patch("src.staff_steps.recommender._generate_gemini_answer") as generate:
        answer, next_result = answer_staff_chat("그 공고의 업무는 뭐야?", {"staffRecruitmentId":1,"content":"outdated"})
    assert "비활성화" in answer and "삭제" in answer
    assert next_result is None
    generate.assert_not_called()


def test_backend_failure_is_not_disguised_as_removed_post():
    with patch("src.staff_steps.recommender.load_staff_recruitment", side_effect=RuntimeError("HTTP 500")):
        with pytest.raises(RuntimeError):
            answer_staff_chat("그 공고의 업무는 뭐야?", {"staffRecruitmentId":1})


def test_api_returns_200_and_clears_context_after_post_disappears():
    context={"activeDomain":"staff_step","domainStates":{"staff_step":{"staffRecruitmentId":1,"content":"stale"}}}
    with patch("src.chat.orchestrator.route_chat_query", return_value=RouteDecision(ChatDomain.STAFF_STEP,1.0,"test")), \
         patch("src.chat.orchestrator.is_staff_index_ready", return_value=True), \
         patch("src.staff_steps.recommender.load_staff_recruitment", side_effect=StaffRecruitmentUnavailable), \
         patch("src.staff_steps.recommender.load_staff_recruitments") as load_all:
        client=TestClient(app)
        first=client.post("/chat",json={"message":"그 공고의 업무는 뭐야?","context":context})
        assert first.status_code==200
        body=first.json()
        assert body["domain"]=="staff_step"
        assert "staff_step" not in body["context"]["domainStates"]
        second=client.post("/chat",json={"message":"그 공고 근무는?","sessionId":body["sessionId"]})
        assert second.status_code==200
        assert "어떤 공고" in second.json()["answer"]
        load_all.assert_not_called()
        client.delete("/chat/"+body["sessionId"])
