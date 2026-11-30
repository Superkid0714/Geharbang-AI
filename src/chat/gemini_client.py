"""Bound external generation calls so a stalled provider cannot hold inference forever."""
def create_gemini_client(api_key: str, timeout_ms: int = 15000):
    from google import genai
    from google.genai import types
    return genai.Client(api_key=api_key, http_options=types.HttpOptions(
        timeout=timeout_ms, retry_options=types.HttpRetryOptions(attempts=1),
    ))
