import os

from langchain_openai import ChatOpenAI

DEFAULT_MODEL_NAME = "gpt-4o-2024-05-13"


def get_model_name() -> str:
    return os.environ.get("LLM_MODEL_NAME", DEFAULT_MODEL_NAME)


def build_chat_llm(**kwargs) -> ChatOpenAI:
    """
    Build a ChatOpenAI instance configured from the environment:
      LLM_MODEL_NAME    model id (default: gpt-4o-2024-05-13)
      LLM_BASE_URL      OpenAI-compatible endpoint, e.g. https://openrouter.ai/api/v1
      OPENROUTER_API_KEY / OPENAI_API_KEY  key matching the endpoint
    Keyword arguments override the environment (e.g. model=..., temperature=...).
    """
    params = {"model": get_model_name()}

    base_url = os.environ.get("LLM_BASE_URL")
    if base_url:
        params["base_url"] = base_url
        if "openrouter.ai" in base_url:
            params["api_key"] = (
                os.environ.get("OPENROUTER_API_KEY")
                or os.environ.get("OPENAI_API_KEY")
            )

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
