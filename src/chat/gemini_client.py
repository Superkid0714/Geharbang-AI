"""Bound external generation calls so a stalled provider cannot hold inference forever."""
import logging
import random
import time
import httpx

logger = logging.getLogger(__name__)


class GeminiGenerationError(RuntimeError):
    def __init__(self, category: str, retryable: bool, code=None):
        super().__init__("AI 답변을 생성하지 못했어요. 잠시 후 다시 시도해 주세요.")
        self.category = category
        self.retryable = retryable
        self.code = code


def generate_text(api_key: str, model: str, prompt: str) -> str:
    """At most two attempts within a 25s budget; never log keys or prompt text."""
    started = time.monotonic()
    for attempt in range(2):
        remaining = 25 - (time.monotonic() - started)
        client = create_gemini_client(api_key, timeout_ms=min(12000, int(remaining * 1000)))
        try:
            response = client.models.generate_content(model=model, contents=prompt)
            text = response.text
            if not isinstance(text, str) or not text.strip():
                raise GeminiGenerationError("empty_response", False)
            logger.info("Gemini generation success attempt=%d elapsed=%.2f", attempt + 1, time.monotonic() - started)
            return text.strip()
        except Exception as error:
            code = getattr(error, "code", None)
            network = isinstance(error, (TimeoutError, httpx.TransportError))
            retryable = network or code in {408, 429, 500, 502, 503, 504}
            category = ("timeout" if isinstance(error, (TimeoutError, httpx.TimeoutException)) else
                        "network" if network else "rate_limit" if code == 429 else
                        "upstream" if retryable else "empty_response" if isinstance(error, GeminiGenerationError) else "request")
            logger.warning("Gemini generation failed category=%s code=%s type=%s attempt=%d elapsed=%.2f",
                           category, code, type(error).__name__, attempt + 1, time.monotonic() - started)
            delay = random.uniform(0.5, 1.0)
            # Quota errors need operator action or a longer backoff: do not
            # immediately consume more quota. SDK retries remain disabled.
            if attempt == 0 and retryable and code != 429 and 25 - (time.monotonic() - started) - delay >= 10.1:
                time.sleep(delay)
                continue
            raise GeminiGenerationError(category, retryable, code) from error
        finally:
            client.close()


def create_gemini_client(api_key: str, timeout_ms: int = 15000):
    from google import genai
    from google.genai import types
    return genai.Client(api_key=api_key, http_options=types.HttpOptions(
        timeout=timeout_ms, retry_options=types.HttpRetryOptions(attempts=1),
    ))
