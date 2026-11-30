from types import SimpleNamespace
from unittest.mock import Mock, patch
import pytest
from src.chat.gemini_client import GeminiGenerationError, generate_text
from src.guesthouses.recommender import _guesthouse_answer
from src.staff_steps.recommender import answer_staff_chat
from test_staff_steps import SAMPLE
from src.staff_steps.data_loader import validate_staff_recruitments_payload
from src.chat.router import route_chat_query
from src.chat.schemas import ChatDomain, RouteDecision


class ProviderError(Exception):
    def __init__(self, code):
        self.code = code
        super().__init__("never-log-this-key-or-prompt")


def test_routing_failure_keeps_an_unambiguous_domain_keyword():
    with patch.dict("os.environ", {"GEMINI_API_KEY":"test-key"}), \
         patch("src.chat.router._route_with_gemini", return_value=RouteDecision(ChatDomain.OUT_OF_SCOPE,0.4,"llm_routing_failed")):
        assert route_chat_query("게하 추천해줘").domain == ChatDomain.GUESTHOUSE


def test_transient_error_retries_once_and_closes_clients(caplog):
    client = Mock()
    client.models.generate_content.side_effect = [ProviderError(503), SimpleNamespace(text="정상 응답")]
    with patch("src.chat.gemini_client.create_gemini_client", return_value=client) as factory, \
         patch("src.chat.gemini_client.time.sleep"):
        assert generate_text("secret-key", "test-model", "private-prompt") == "정상 응답"
    assert client.models.generate_content.call_count == 2
    assert client.close.call_count == 2
    assert all(call.kwargs["timeout_ms"] <= 12000 for call in factory.call_args_list)
    assert "category=upstream" in caplog.text
    for secret in ["secret-key", "private-prompt", "never-log-this-key-or-prompt"]:
        assert secret not in caplog.text


@pytest.mark.parametrize("code", [400, 401, 403, 429])
def test_request_and_quota_errors_are_not_immediately_retried(code):
    client = Mock()
    client.models.generate_content.side_effect = ProviderError(code)
    with patch("src.chat.gemini_client.create_gemini_client", return_value=client):
        with pytest.raises(GeminiGenerationError) as caught:
            generate_text("key", "model", "prompt")
    assert client.models.generate_content.call_count == 1
    assert caught.value.retryable == (code == 429)


def test_time_budget_prevents_late_retry():
    clock = [0.0]
    client = Mock()
    def timeout(**kwargs):
        clock[0] = 16.0
        raise TimeoutError()
    client.models.generate_content.side_effect = timeout
    with patch("src.chat.gemini_client.create_gemini_client", return_value=client), \
         patch("src.chat.gemini_client.time.monotonic", side_effect=lambda: clock[0]):
        with pytest.raises(GeminiGenerationError):
            generate_text("key", "model", "prompt")
    assert client.models.generate_content.call_count == 1


def test_repeated_server_failure_is_bounded():
    client = Mock()
    client.models.generate_content.side_effect = ProviderError(504)
    with patch("src.chat.gemini_client.create_gemini_client", return_value=client), \
         patch("src.chat.gemini_client.time.sleep"):
        with pytest.raises(GeminiGenerationError) as caught:
            generate_text("key", "model", "prompt")
    assert client.models.generate_content.call_count == 2
    assert caught.value.retryable


def test_empty_response_does_not_return_sdk_metadata():
    client = Mock()
    client.models.generate_content.return_value = SimpleNamespace(text=None)
    with patch("src.chat.gemini_client.create_gemini_client", return_value=client):
        with pytest.raises(GeminiGenerationError) as caught:
            generate_text("key", "model", "prompt")
    assert caught.value.category == "empty_response"
    assert client.models.generate_content.call_count == 1


def test_guesthouse_outage_fallback_uses_only_selected_record():
    with patch("src.guesthouses.recommender._generate_gemini_answer", side_effect=GeminiGenerationError("upstream", True, 503)):
        answer = _guesthouse_answer("private prompt", {"guestHouseName":"확인된 숙소"})
    assert "확인된 숙소" in answer and "AI 설명" in answer
    assert "private prompt" not in answer


def test_auth_failure_is_not_hidden_as_a_successful_recommendation():
    with patch("src.guesthouses.recommender._generate_gemini_answer", side_effect=GeminiGenerationError("request", False, 403)):
        with pytest.raises(GeminiGenerationError):
            _guesthouse_answer("prompt", {"guestHouseName":"숙소"})


def test_staff_outage_preserves_grounded_candidate():
    with patch("src.staff_steps.recommender.load_staff_recruitments", return_value=validate_staff_recruitments_payload(SAMPLE)), \
         patch("src.staff_steps.recommender.search_staff_recruitments", return_value=[]), \
         patch("src.staff_steps.recommender._generate_gemini_answer", side_effect=GeminiGenerationError("upstream", True, 503)):
        answer, state = answer_staff_chat("애월 스텝 공고 추천해줘")
    assert state["staffRecruitmentId"] == 12
    assert "테스트 게하" in answer and "애월 한 달 스텝 모집" in answer
    assert "AI 설명" in answer
