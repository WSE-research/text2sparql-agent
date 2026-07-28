"""
Generic entity and relation linking through the SPARQL endpoint itself
(implementation plan WP1).

The KG-specific linkers we ship (Falcon for DBpedia, wbsearchentities for
Wikidata, the corporate REST service) are external web services, and no such
service exists for most knowledge graphs -- DBLP, ORKG, UniProt, Freebase
dumps, or any KG a user injects at task time. These tools therefore look
candidates up *in the knowledge graph itself*, using whatever the profiler
found: the endpoint's full-text extension when it has one, otherwise a
filter over the label properties that actually carry data there.

The tools are built per endpoint and closed over its profile:

    tools = build_kg_tools(endpoint, profile)   # [entity tool, relation tool]
"""
import logging
import re

from langchain.tools import tool

from services.kg_profile import get_profile
from services.ld_utils import execute

MAX_TERMS = 5          # terms linked per call
CANDIDATES_PER_TERM = 3
MAX_LABEL_PROPERTIES = 4
# short on purpose: a lookup that is too expensive for this graph should fail
# fast so the next, cheaper strategy gets its turn
QUERY_TIMEOUT_S = 10

# Full-text search patterns per extension the profiler can detect. Each yields
# ?uri and ?label for a search term.
FULLTEXT_TEMPLATES = {
    "virtuoso_bif_contains": """SELECT DISTINCT ?uri ?label WHERE {{
  ?uri <{label_property}> ?label .
  ?label bif:contains "{term_quoted}" .
  {type_filter}
}} LIMIT {limit}""",
    "jena_text_query": """PREFIX text: <http://jena.apache.org/text#>
SELECT DISTINCT ?uri ?label WHERE {{
  ?uri text:query "{term_escaped}" .
  ?uri <{label_property}> ?label .
  {type_filter}
}} LIMIT {limit}""",
    "blazegraph_bds_search": """PREFIX bds: <http://www.bigdata.com/rdf/search#>
SELECT DISTINCT ?uri ?label WHERE {{
  ?label bds:search "{term_escaped}" .
  ?uri <{label_property}> ?label .
  {type_filter}
}} LIMIT {limit}""",
    "qlever_contains_word": """SELECT DISTINCT ?uri ?label WHERE {{
  ?text ql:contains-entity ?uri .
  ?text ql:contains-word "{term_escaped}" .
  ?uri <{label_property}> ?label .
  {type_filter}
}} LIMIT {limit}""",
}

# Exact label match: index-backed on every engine, so it is tried first.
EXACT_TEMPLATE = """SELECT DISTINCT ?uri ?label WHERE {{
  ?uri <{label_property}> ?label .
  VALUES ?label {{ "{term_escaped}" }}
  {type_filter}
}} LIMIT {limit}"""

# Portable fallback: a case-insensitive match over a label property. Works on
# every SPARQL 1.1 endpoint, but is only affordable with a LIMIT.
FILTER_TEMPLATE = """SELECT DISTINCT ?uri ?label WHERE {{
  ?uri <{label_property}> ?label .
  FILTER(CONTAINS(LCASE(STR(?label)), "{term_escaped}"))
  {lang_filter}
  {type_filter}
}} LIMIT {limit}"""

# Restrict relation lookups to things declared as properties, so a search for
# "author" does not return every entity whose label contains it.
PROPERTY_TYPE_FILTER = """?uri a ?propertyType .
  VALUES ?propertyType {
    <http://www.w3.org/1999/02/22-rdf-syntax-ns#Property>
    <http://www.w3.org/2002/07/owl#ObjectProperty>
    <http://www.w3.org/2002/07/owl#DatatypeProperty>
  }"""


def _escape(term: str) -> str:
    """Neutralize quotes and backslashes so a term cannot break out of a literal."""
    return term.replace("\\", "\\\\").replace('"', '\\"')


def _bif_contains_term(term: str) -> str:
    """Virtuoso's bif:contains takes word patterns, not a phrase."""
    words = [w for w in re.split(r"\W+", term) if len(w) > 1]
    return " and ".join(f"'{w}'" for w in words) if words else f"'{_escape(term)}'"


def _search(endpoint: str, profile: dict, term: str, is_property: bool) -> list:
    """
    Candidates for one term, cheapest lookup first.

    Ordering is what makes this work on large graphs: an exact label match is
    index-backed and answers instantly, while a substring scan is linear in
    the number of values of the property being scanned -- fine over a narrow
    property like dblp:title, but a timeout over every rdfs:label in the
    graph. Each attempt therefore fails fast and the next one is tried.
    """
    label_properties = profile.get("label_properties") or [
        "http://www.w3.org/2000/01/rdf-schema#label"]
    label_properties = label_properties[:MAX_LABEL_PROPERTIES]
    fulltext = [f for f in profile.get("fulltext", []) if f in FULLTEXT_TEMPLATES]
    type_filter = PROPERTY_TYPE_FILTER if is_property else ""

    attempts = []
    for label_property in label_properties:
        attempts.append(EXACT_TEMPLATE.format(
            label_property=label_property,
            term_escaped=_escape(term),
            type_filter=type_filter,
            limit=CANDIDATES_PER_TERM,
        ))
    for extension in fulltext[:1]:
        attempts.append(FULLTEXT_TEMPLATES[extension].format(
            label_property=label_properties[0],
            term_escaped=_escape(term),
            term_quoted=_bif_contains_term(term),
            type_filter=type_filter,
            limit=CANDIDATES_PER_TERM,
        ))
    for label_property in label_properties:
        attempts.append(FILTER_TEMPLATE.format(
            label_property=label_property,
            term_escaped=_escape(term.lower()),
            lang_filter='FILTER(LANG(?label) = "" || LANGMATCHES(LANG(?label), "en"))',
            type_filter=type_filter,
            limit=CANDIDATES_PER_TERM,
        ))

    for query in attempts:
        result = execute(query, endpoint_url=endpoint, prefixes=[], timeout=QUERY_TIMEOUT_S)
        if result["status"] not in ("ok", "empty"):
            # a scan that is too expensive for this graph is worth knowing about
            logging.info("kg_tools: lookup for %r gave %s, trying the next strategy",
                         term, result["status"])
            continue
        if result["status"] == "empty":
            continue
        bindings = result["response"].get("results", {}).get("bindings", [])
        candidates = [
            {"label": b["label"]["value"], "uri": b["uri"]["value"]}
            for b in bindings if "uri" in b and "label" in b
        ]
        if candidates:
            return candidates
    return []


def _tokens(text: str) -> list:
    """
    Comparable tokens for a label or search term.

    Vocabulary labels are usually camelCase or snake_case identifiers
    ("authoredBy", "has_functional_parent") while users write "authored by",
    so both sides are split into lowercase word tokens before comparison.
    """
    spaced = re.sub(r"(?<=[a-z0-9])(?=[A-Z])", " ", text)
    return [t for t in re.split(r"[^A-Za-z0-9]+", spaced.lower()) if t]


def _match_profile_vocabulary(profile: dict, term: str, key: str) -> list:
    """
    Rank the vocabulary the profiler already harvested against a search term.

    Properties are a small, closed set that profiling has already collected
    with labels, so matching them locally costs nothing, needs no endpoint
    round-trip, and copes with camelCase identifiers that a CONTAINS filter
    over labels would miss.
    """
    wanted = _tokens(term)
    if not wanted:
        return []
    scored = []
    for item in profile.get(key, []):
        label = item.get("label") or ""
        candidate = set(_tokens(label)) | set(_tokens(item["uri"].rsplit("/", 1)[-1]))
        if not candidate:
            continue
        shared = len(set(wanted) & candidate)
        if not shared:
            continue
        # prefer candidates that cover the term and add little else
        score = shared / len(set(wanted)) + shared / len(candidate)
        scored.append((score, {"label": label or item["uri"], "uri": item["uri"]}))
    scored.sort(key=lambda s: s[0], reverse=True)
    return [candidate for _, candidate in scored[:CANDIDATES_PER_TERM]]


def _link(endpoint: str, profile: dict, terms: list, is_property: bool) -> list:
    linked = []
    for term in list(terms)[:MAX_TERMS]:
        if not isinstance(term, str) or not term.strip():
            continue
        term = term.strip()
        try:
            candidates = []
            if is_property:
                candidates = _match_profile_vocabulary(profile, term, "properties")
            if not candidates:
                candidates = _search(endpoint, profile, term, is_property)
            linked += candidates
        except Exception as e:  # a linking failure must not abort the workflow
            logging.warning("kg_tools: linking '%s' failed: %s", term, e)
    return linked


def build_kg_tools(endpoint: str, profile: dict = None) -> list:
    """
    Entity- and relation-linking tools bound to one endpoint.

    Returns [entity_tool, relation_tool] in the shape LLMAgentBase expects.
    """
    profile = profile if profile is not None else get_profile(endpoint)

    @tool("kg_search_entity")
    def kg_search_entity(ne_list: list) -> list:
        """Link named entity strings to knowledge graph URIs by searching the knowledge graph for matching labels. Returns a list of {"label", "uri"} candidates."""
        return _link(endpoint, profile, ne_list, is_property=False)

    @tool("kg_search_property")
    def kg_search_property(rel_list: list) -> list:
        """Link relation strings to knowledge graph property URIs by searching the knowledge graph for matching property labels. Returns a list of {"label", "uri"} candidates."""
        return _link(endpoint, profile, rel_list, is_property=True)

    return [kg_search_entity, kg_search_property]
