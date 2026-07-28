from services.llm_config import api_key_for, thinking_disabled_body


def test_explicit_key_wins_so_any_openai_compatible_server_works(monkeypatch):
    """A self-hosted vLLM needs its own token; an OpenRouter key authenticates nothing there."""
    monkeypatch.setenv("LLM_API_KEY", "gpu-server-token")
    monkeypatch.setenv("OPENROUTER_API_KEY", "openrouter-key")
    monkeypatch.setenv("OPENAI_API_KEY", "openai-key")

    assert api_key_for("http://h200:8081/v1") == "gpu-server-token"
    assert api_key_for("https://openrouter.ai/api/v1") == "gpu-server-token"


def test_openrouter_key_is_used_for_openrouter(monkeypatch):
    monkeypatch.delenv("LLM_API_KEY", raising=False)
    monkeypatch.setenv("OPENROUTER_API_KEY", "openrouter-key")
    monkeypatch.setenv("OPENAI_API_KEY", "openai-key")

    assert api_key_for("https://openrouter.ai/api/v1") == "openrouter-key"


def test_openai_key_is_the_last_resort(monkeypatch):
    monkeypatch.delenv("LLM_API_KEY", raising=False)
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    monkeypatch.setenv("OPENAI_API_KEY", "openai-key")

    assert api_key_for("http://gpu01:8081/v1") == "openai-key"
    assert api_key_for(None) == "openai-key"


def test_qwen3_gets_thinking_disabled_automatically(monkeypatch):
    monkeypatch.delenv("LLM_DISABLE_THINKING", raising=False)
    body = thinking_disabled_body("Qwen/Qwen3-32B")
    assert body == {"chat_template_kwargs": {"enable_thinking": False}}
    assert thinking_disabled_body("Qwen/Qwen3.6-27B")["chat_template_kwargs"]


def test_non_qwen3_models_are_left_alone(monkeypatch):
    monkeypatch.delenv("LLM_DISABLE_THINKING", raising=False)
    assert thinking_disabled_body("Qwen/Qwen2.5-32B-Instruct") == {}
    assert thinking_disabled_body("openrouter/free") == {}
    assert thinking_disabled_body("") == {}


def test_thinking_suppression_can_be_forced_or_disabled(monkeypatch):
    monkeypatch.setenv("LLM_DISABLE_THINKING", "1")
    assert thinking_disabled_body("Qwen/Qwen2.5-7B-Instruct")["chat_template_kwargs"]

    monkeypatch.setenv("LLM_DISABLE_THINKING", "0")
    assert thinking_disabled_body("Qwen/Qwen3-32B") == {}
