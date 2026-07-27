"""
Prompt templates for any knowledge graph (implementation plan WP1).

The shipped prompt modules are hand-written per knowledge graph and name it
explicitly ("over Wikidata", "wd:Q… URIs"). This module renders the same four
prompts from a KG profile instead, so an endpoint injected at task time gets
prompts describing *its* vocabulary, prefixes and dialect.

`render(profile)` returns an object with the same interface as
`prompts.dbpedia` / `prompts.wikidata` (system_prompt, last_task,
planner_prompt_dct, feedback_step_dict), which LLMAgentBase consumes.
"""
from types import SimpleNamespace
from urllib.parse import urlparse

MAX_CLASSES_SHOWN = 25
MAX_PROPERTIES_SHOWN = 40


def kg_label(profile: dict) -> str:
    """A human-readable name for the knowledge graph, derived from its endpoint."""
    host = (urlparse(profile.get("endpoint", "")).hostname or "the knowledge graph")
    return host.replace("sparql.", "").replace("query.", "").replace("www.", "")


def _vocabulary_block(profile: dict) -> str:
    classes = profile.get("classes", [])[:MAX_CLASSES_SHOWN]
    properties = profile.get("properties", [])[:MAX_PROPERTIES_SHOWN]
    lines = []
    if classes:
        lines.append("Classes present in this knowledge graph:")
        lines += [f"  {c.get('label') or ''} <{c['uri']}>" for c in classes]
    if properties:
        lines.append("Properties present in this knowledge graph:")
        lines += [f"  {p.get('label') or ''} <{p['uri']}>" for p in properties]
    if not lines:
        return ("The vocabulary of this knowledge graph could not be sampled. "
                "Discover it with the linking tools before writing the query.")
    lines.append("This is a sample, not the complete vocabulary: use the "
                 "linking tools for anything not listed here.")
    return "\n".join(lines)


def _prefix_block(profile: dict) -> str:
    declarations = [list(p.values())[0] for p in profile.get("prefixes", [])]
    return "\n".join(declarations) if declarations else "(no prefixes discovered)"


def render(profile: dict) -> SimpleNamespace:
    """Build the prompt module for one profiled endpoint."""
    name = kg_label(profile)
    vocabulary = _vocabulary_block(profile)
    prefixes = _prefix_block(profile)
    dialect = "\n".join(profile.get("dialect_notes", []))
    dialect_block = f"\nDialect notes:\n{dialect}\n" if dialect else ""

    system_prompt = {"en": f"""You are an intelligent Knowledge Graph-based Question Answering system.
You answer questions over the knowledge graph served at {profile.get('endpoint')} ({name}).

{vocabulary}

Prefixes you may use (they are declared automatically):
{prefixes}
{dialect_block}
Use the linking tools to resolve names and relations from the question to
URIs of this knowledge graph. Never invent URIs: every URI in your query must
come from the vocabulary above or from a linking tool result."""}

    last_task = {"en": """Make sure that the query is formatted correctly. No extra text. No markdown. Just plain SPARQL query.
Determine whether to output a URI (SELECT ?uri), number (COUNT), date, boolean (ASK), string (SELECT ?label)."""}

    planner_prompt_dct = {"en": f"""For the given objective, come up with a simple step by step plan to write a SPARQL query.
This plan should involve individual tasks (e.g., **named entity linking**, **relation linking**), that if executed correctly will yield the correct SPARQL.
Do not add any superfluous steps.
Be very specific when defining the steps e.g.,: "Link the following named entities: Name Surname, ..."
The result of the final step should be the final SPARQL query over {name}. Don't propose to execute the query.
At the end step you MUST output exactly **ONE** SPARQL query over {name} string **without extra text or markdown**.

Objective: {{objective}}

Formatting instructions:
Just output the valid JSON with the list of strings as follows: {{{{"plan": ["step1", "step2", ...]}}}} Put every step to the list
Only output VALID JSON without escape chars: {{{{"plan": ["step1", "step2", ...]}}}}
Make sure that the output is VALID JSON"""}

    feedback_step_dict = {"en": """
    This is feedback to your generated SPARQL query produced by executing it on a triplestore.
    Please rework your query if neccessary.

    Initial question: {question}
    Your query:
    {query}

    --- Start triplestore response ---
    {feedback}
    --- End triplestore response ---

    {last_task}
    """}

    return SimpleNamespace(
        system_prompt=system_prompt,
        last_task=last_task,
        planner_prompt_dct=planner_prompt_dct,
        feedback_step_dict=feedback_step_dict,
    )
