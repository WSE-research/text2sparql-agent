"""
The knowledge-base-agnostic agent (implementation plan WP1).

Every other agent in this package is bound to one knowledge graph at import
time: its endpoint, prompts, prefixes, linking tools and in-context-learning
pool are all declared as class attributes. LLMAgentGeneric derives all of them
from the endpoint alone, at task time, by profiling the endpoint once (see
services/kg_profile.py) and caching the result. It therefore answers questions
over a knowledge graph nobody has written code for -- the injection path of
`GET /api?question=...&endpoint=...`.

An in-context-learning pool is optional here: without one the agent starts
cold and relies on the profiled vocabulary alone.
"""
import logging

from prompts import generic as generic_prompts
from services.kg_profile import get_profile
from services.kg_tools import build_kg_tools
from services.llm_agent_base import LLMAgentBase


class LLMAgentGeneric(LLMAgentBase):
    """LLM agent for an arbitrary SPARQL endpoint, configured from its profile."""

    agent_name = "generic"
    use_eat_step = True
    icl_dataset_template = None  # cold start unless a pool is passed in

    def __init__(self, endpoint: str, lang: str = "en", profile: dict = None,
                 icl_dataset_template: str = None, refresh_profile: bool = False,
                 **kwargs):
        if not endpoint:
            raise ValueError("LLMAgentGeneric requires an endpoint")

        self.profile = profile if profile is not None else get_profile(
            endpoint, refresh=refresh_profile)
        if not self.profile.get("reachable"):
            logging.warning(
                "generic: %s was not reachable during profiling (%s); the agent "
                "runs with an empty vocabulary and will rely on the repair step",
                endpoint, "; ".join(self.profile.get("errors", [])) or "no detail")

        # everything KG-specific, derived from the profile instead of declared
        self.prompts = generic_prompts.render(self.profile)
        self.sparql_prefixes = self.profile.get("prefixes") or None
        if icl_dataset_template:
            self.icl_dataset_template = icl_dataset_template

        super().__init__(
            endpoint=endpoint,
            lang=lang,
            tools=build_kg_tools(endpoint, self.profile),
            **kwargs,
        )
        self.agent_name = f"generic:{generic_prompts.kg_label(self.profile)}"
