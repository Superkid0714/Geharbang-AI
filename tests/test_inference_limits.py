from types import SimpleNamespace
from unittest.mock import Mock, patch
import pytest
from fastapi import HTTPException
from src.api import main
from src.chat.gemini_client import create_gemini_client
from src.guesthouses.query_analyzer import analyze_recommendation_query


def test_gemini_client_has_deadline_and_no_retries():
    client = Mock()
    types = SimpleNamespace(HttpOptions=lambda **kw: kw, HttpRetryOptions=lambda **kw: kw)
    genai = SimpleNamespace(Client=client, types=types)
    with patch.dict("sys.modules", {"google": SimpleNamespace(genai=genai), "google.genai": genai}):
        create_gemini_client("test-key", 10000)
    options = client.call_args.kwargs["http_options"]
    assert options["timeout"] == 10000
    assert options["retry_options"]["attempts"] == 1


def test_busy_inference_fails_fast_without_unlocking_someone_else():
    lock = Mock()
    lock.acquire.return_value = False
    with patch.object(main, "_inference_lock", lock):
        with pytest.raises(HTTPException) as caught:
            with main._bounded_inference():
                pytest.fail("must not run inference")
    assert caught.value.status_code == 503
    lock.acquire.assert_called_once_with(timeout=5)
    lock.release.assert_not_called()


def test_inference_failure_releases_lock():
    lock = Mock()
    lock.acquire.return_value = True
    with patch.object(main, "_inference_lock", lock), patch.object(main.faulthandler, "dump_traceback_later"), \
         patch.object(main.faulthandler, "cancel_dump_traceback_later"):
        with pytest.raises(RuntimeError):
            with main._bounded_inference():
                raise RuntimeError("provider unavailable")
    lock.release.assert_called_once()


def test_analysis_timeout_preserves_numeric_filters():
    with patch("src.guesthouses.query_analyzer._generate_gemini_analysis", side_effect=TimeoutError):
        result = analyze_recommendation_query("제주시 1박 3만원 이하 숙소 추천")
    assert result["hardConditions"]["region"] == "제주시"
    assert result["hardConditions"]["maxPricePerNight"] == 30000
