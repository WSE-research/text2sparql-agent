import os
import re

from langchain_openai import ChatOpenAI

DEFAULT_MODEL_NAME = "gpt-4o-2024-05-13"


def get_model_name() -> str:
    return os.environ.get("LLM_MODEL_NAME", DEFAULT_MODEL_NAME)


def api_key_for(base_url: str = None) -> str:
    """
    The key to authenticate with, for whichever endpoint is configured.

    LLM_API_KEY wins, so any OpenAI-compatible server can be used -- a
    self-hosted vLLM behind the GPU-server manager needs its own bearer token,
    and sending an OpenRouter key there authenticates nothing.
    """
    explicit = os.environ.get("LLM_API_KEY")
    if explicit:
        return explicit
    if base_url and "openrouter.ai" in base_url:
        return os.environ.get("OPENROUTER_API_KEY") or os.environ.get("OPENAI_API_KEY")
    return os.environ.get("OPENAI_API_KEY")


def thinking_disabled_body(model: str) -> dict:
    """
    Extra request body suppressing "thinking" output where a model emits it.

    Qwen3 and later wrap their answer in <think>...</think> unless told not to.
    The agent parses a SPARQL query out of the reply, so leaving it on breaks
    generation outright rather than merely padding the output.
    """
    if os.environ.get("LLM_DISABLE_THINKING", "auto").lower() in ("0", "false", "no"):
        return {}
    looks_like_qwen3 = re.search(r"qwen-?3", model or "", re.IGNORECASE)
    if os.environ.get("LLM_DISABLE_THINKING", "auto").lower() == "auto" and not looks_like_qwen3:
        return {}
    return {"chat_template_kwargs": {"enable_thinking": False}}


def build_chat_llm(**kwargs) -> ChatOpenAI:
    """
    Build a ChatOpenAI instance configured from the environment:
      LLM_MODEL_NAME    model id (default: gpt-4o-2024-05-13)
      LLM_BASE_URL      OpenAI-compatible endpoint, e.g. https://openrouter.ai/api/v1
                        or http://h200:8081/v1 for the GPU-server vLLM manager
      LLM_API_KEY       key for that endpoint; falls back to
                        OPENROUTER_API_KEY / OPENAI_API_KEY
      LLM_DISABLE_THINKING  auto (default) | 1 | 0 -- see thinking_disabled_body
      LLM_TEMPERATURE   sampling temperature of every call (default 0)
      LLM_EXTRA_BODY    JSON object merged into every request body
    Keyword arguments override the environment (e.g. model=..., temperature=...).
    """
    model = kwargs.get("model") or get_model_name()
    params = {"model": model}

    base_url = os.environ.get("LLM_BASE_URL")
    if base_url:
        params["base_url"] = base_url
        params["api_key"] = api_key_for(base_url)

    extra_body = thinking_disabled_body(model)
    # LLM_EXTRA_BODY: a JSON object merged into every request body, e.g. the
    # OpenRouter provider pin and reasoning switch of a run:
    #   {"provider": {"order": ["deepinfra/fp8"], "allow_fallbacks": false},
    #    "reasoning": {"enabled": false}}
    extra_json = os.environ.get("LLM_EXTRA_BODY")
    if extra_json:
        import json
        extra_body = {**extra_body, **json.loads(extra_json)}
    if extra_body:
        params["extra_body"] = extra_body

    # Decoding is frozen for the P1 runs: temperature 0 for every call unless a
    # caller passes its own (LLM_TEMPERATURE overrides the default).
    params["temperature"] = float(os.environ.get("LLM_TEMPERATURE", "0"))
    params.update(kwargs)
    return ChatOpenAI(**params)


def get_agent_prompt():
    """
    The prompt for the tool-calling agent: a local equivalent of
    hwchase17/openai-functions-agent, so agent startup never depends on
    LangChain hub availability. Set AGENT_PROMPT_FROM_HUB=1 to pull the hub
    version instead (legacy behavior).
    """
    if os.environ.get("AGENT_PROMPT_FROM_HUB") == "1":
        from langchain import hub
        return hub.pull("hwchase17/openai-functions-agent")
    from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
    return ChatPromptTemplate.from_messages([
        ("system", "You are a helpful assistant"),
        MessagesPlaceholder("chat_history", optional=True),
        ("human", "{input}"),
        MessagesPlaceholder("agent_scratchpad"),
    ])
