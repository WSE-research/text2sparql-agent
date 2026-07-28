"""
Online knowledge-graph profiling (implementation plan WP1).

The agent is meant to work against *any* SPARQL endpoint injected at task
time. Everything it needs to know about a knowledge graph -- which query
engine serves it, which full-text extension is available for entity lookup,
which classes and properties exist, which properties carry labels, and which
namespace prefixes to declare -- is therefore discovered *online at first
contact* and cached, instead of being hand-written per knowledge graph.

Every probe is individually bounded and degrades gracefully: a profile built
from prefixes alone is still a usable profile, so huge or slow endpoints
never block the agent.

Usage:
    from services.kg_profile import get_profile
    profile = get_profile("https://sparql.dblp.org/sparql")

    # offline warm-up / inspection:
    python -m services.kg_profile https://sparql.dblp.org/sparql [--refresh]
"""
import hashlib
import json
import logging
import os
import re
import time
from collections import Counter
from urllib.parse import urlparse

from SPARQLWrapper import SPARQLWrapper, JSON

PROFILE_DIR = os.path.join("data", "kg-profiles")
USER_AGENT = "mKGQAgent/0.1 (https://github.com/WSE-research/text2sparql-agent)"

# budget for one full profiling run; probes are skipped once it is exhausted
TOTAL_BUDGET_S = 60
PROBE_TIMEOUT_S = 10

N_CLASSES = 50
N_PROPERTIES = 150

# Namespaces we can name; anything else gets a generated prefix.
WELL_KNOWN_PREFIXES = {
    "http://www.w3.org/1999/02/22-rdf-syntax-ns#": "rdf",
    "http://www.w3.org/2000/01/rdf-schema#": "rdfs",
    "http://www.w3.org/2002/07/owl#": "owl",
    "http://www.w3.org/2001/XMLSchema#": "xsd",
    "http://www.w3.org/2004/02/skos/core#": "skos",
    "http://xmlns.com/foaf/0.1/": "foaf",
    "http://purl.org/dc/elements/1.1/": "dc",
    "http://purl.org/dc/terms/": "dct",
    "http://schema.org/": "schema",
    "https://schema.org/": "schema",
    "http://rdfs.org/ns/void#": "void",
    "http://www.w3.org/ns/prov#": "prov",
    "http://purl.org/vocab/vann/": "vann",
    "http://dbpedia.org/ontology/": "dbo",
    "http://dbpedia.org/property/": "dbp",
    "http://dbpedia.org/resource/": "dbr",
    "http://www.wikidata.org/entity/": "wd",
    "http://www.wikidata.org/prop/direct/": "wdt",
    "http://www.wikidata.org/prop/": "p",
    "http://www.wikidata.org/prop/statement/": "ps",
    "http://www.wikidata.org/prop/qualifier/": "pq",
    "https://dblp.org/rdf/schema#": "dblp",
    "http://purl.org/spar/datacite/": "datacite",
    "http://www.w3.org/ns/org#": "org",
    "http://www.geonames.org/ontology#": "gn",
}

# Triplestore-internal namespaces: Virtuoso in particular serves its own
# system graphs in the default graph, which would otherwise dominate a
# frequency-ranked vocabulary sample.
SYSTEM_NAMESPACES = (
    "http://www.openlinksw.com/",
    "http://localhost:8890/",
    "http://www.w3.org/ns/sparql-service-description#",
    "http://www.w3.org/ns/ldp#",
    "urn:core:services:",
    "urn:activitystreams-owl:",
    "http://rdfs.org/sioc/",
    "nodeID:",
)

# Local names that mark a knowledge graph's own naming property, used to
# extend the standard candidates with what the profiled vocabulary offers.
LABEL_LOCAL_NAMES = {
    "label", "title", "name", "preflabel", "altlabel", "fullname",
    "displayname", "prefname",
}

# Label properties probed, most specific first.
LABEL_PROPERTY_CANDIDATES = [
    "http://www.w3.org/2000/01/rdf-schema#label",
    "http://www.w3.org/2004/02/skos/core#prefLabel",
    "http://schema.org/name",
    "http://xmlns.com/foaf/0.1/name",
    "http://purl.org/dc/terms/title",
    "http://purl.org/dc/elements/1.1/title",
]

# Full-text extensions: name -> a query that only parses/executes on an
# endpoint providing it.
FULLTEXT_PROBES = {
    "virtuoso_bif_contains": """SELECT ?s WHERE { ?s ?p ?o . ?o bif:contains "berlin" } LIMIT 1""",
    "jena_text_query": """PREFIX text: <http://jena.apache.org/text#>
SELECT ?s WHERE { ?s text:query "berlin" } LIMIT 1""",
    "blazegraph_bds_search": """PREFIX bds: <http://www.bigdata.com/rdf/search#>
SELECT ?s WHERE { ?s bds:search "berlin" } LIMIT 1""",
    "qlever_contains_word": """SELECT ?s WHERE { ?t ql:contains-entity ?s . ?t ql:contains-word "berlin" } LIMIT 1""",
}

# Engine-specific notes handed to the LLM in the generated prompt.
DIALECT_NOTES = {
    "wikidata": "Entities are wd:Q… and direct-claim properties wdt:P…; "
                "full statements use p:/ps:/pq:. Do not use SERVICE wikibase:label.",
    "freebase": "Freebase-style graph: properties and entities share the ns: "
                "namespace (<http://rdf.freebase.com/ns/>).",
}


def _cache_path(endpoint: str) -> str:
    return os.path.join(PROFILE_DIR, hashlib.sha1(endpoint.encode()).hexdigest() + ".json")


class _Budget:
    """Wall-clock budget shared by all probes of one profiling run."""

    def __init__(self, total_s):
        self.deadline = time.time() + total_s

    def left(self):
        return self.deadline - time.time()

    def exhausted(self):
        return self.left() <= 0


def _ask(endpoint: str, query: str, budget: _Budget, timeout: int = PROBE_TIMEOUT_S):
    """Run one probe query; return (bindings, error). Never raises."""
    if budget.exhausted():
        return None, "budget exhausted"
    try:
        sparql = SPARQLWrapper(endpoint, agent=USER_AGENT)
        sparql.setTimeout(int(min(timeout, max(1, budget.left()))))
        sparql.setOnlyConneg(True)
        sparql.setQuery(query)
        sparql.setReturnFormat(JSON)
        response = sparql.query().convert()
        if isinstance(response, dict):
            return response.get("results", {}).get("bindings", []), None
        return None, f"unexpected response type {type(response).__name__}"
    except Exception as e:
        return None, str(e)


def detect_fulltext(endpoint: str, budget: _Budget) -> list:
    """
    Full-text extensions this endpoint really provides.

    A probe must return at least one row to count: engines that do not
    implement an extension often accept its predicate as an ordinary triple
    pattern and answer with zero results instead of an error, so "no error"
    alone would report every extension as supported.
    """
    supported = []
    for name, query in FULLTEXT_PROBES.items():
        bindings, error = _ask(endpoint, query, budget, timeout=8)
        if error is None and bindings:
            supported.append(name)
    return supported


def _is_system_uri(uri: str) -> bool:
    """Triplestore-internal vocabulary that says nothing about the modelled domain."""
    return any(uri.startswith(ns) for ns in SYSTEM_NAMESPACES)


def _sample(endpoint: str, budget: _Budget, variable: str, strategies: list, limit: int) -> tuple:
    """
    Run vocabulary strategies until one yields usable results.

    Endpoints differ by orders of magnitude in size: counting occurrences
    ranks the vocabulary best but times out on billion-triple endpoints,
    where reading the declared schema costs milliseconds instead. Returns
    (items, strategy_name).
    """
    for name, query in strategies:
        bindings, error = _ask(endpoint, query, budget, timeout=20)
        if error is not None or not bindings:
            continue
        items = [
            {"uri": b[variable]["value"],
             "count": int(b["n"]["value"]) if "n" in b else None}
            for b in bindings
            if variable in b and b[variable]["type"] == "uri"
            and not _is_system_uri(b[variable]["value"])
        ]
        if items:
            return items[:limit], name
    return [], "none"


def sample_classes(endpoint: str, budget: _Budget) -> tuple:
    """Classes of the knowledge graph, by the cheapest strategy that works."""
    return _sample(endpoint, budget, "c", [
        ("counted", f"""SELECT ?c (COUNT(?s) AS ?n) WHERE {{ ?s a ?c }}
GROUP BY ?c ORDER BY DESC(?n) LIMIT {N_CLASSES * 2}"""),
        ("schema", f"""PREFIX owl: <http://www.w3.org/2002/07/owl#>
PREFIX rdfs: <http://www.w3.org/2000/01/rdf-schema#>
SELECT DISTINCT ?c WHERE {{ VALUES ?t {{ owl:Class rdfs:Class }} ?c a ?t }}
LIMIT {N_CLASSES * 2}"""),
        ("distinct", f"SELECT DISTINCT ?c WHERE {{ ?s a ?c }} LIMIT {N_CLASSES * 2}"),
    ], N_CLASSES)


def sample_properties(endpoint: str, budget: _Budget) -> tuple:
    """Properties of the knowledge graph, by the cheapest strategy that works."""
    return _sample(endpoint, budget, "p", [
        ("counted", f"""SELECT ?p (COUNT(*) AS ?n) WHERE {{ ?s ?p ?o }}
GROUP BY ?p ORDER BY DESC(?n) LIMIT {N_PROPERTIES * 2}"""),
        ("schema", f"""PREFIX rdf: <http://www.w3.org/1999/02/22-rdf-syntax-ns#>
PREFIX owl: <http://www.w3.org/2002/07/owl#>
SELECT DISTINCT ?p WHERE {{
  VALUES ?t {{ rdf:Property owl:ObjectProperty owl:DatatypeProperty }}
  ?p a ?t
}} LIMIT {N_PROPERTIES * 2}"""),
        ("subject_sample", f"""SELECT DISTINCT ?p WHERE {{
  {{ SELECT ?s WHERE {{ ?s ?x ?y }} LIMIT 200 }}
  ?s ?p ?o
}} LIMIT {N_PROPERTIES * 2}"""),
    ], N_PROPERTIES)


def detect_label_properties(endpoint: str, budget: _Budget, properties: list = None) -> list:
    """
    Label properties that actually carry data on this endpoint.

    Besides the standard vocabularies, the knowledge graph's *own* naming
    properties are picked up from the sampled vocabulary. This matters for
    search cost as much as for coverage: scanning every rdfs:label of a large
    graph times out, while the same scan over a narrow, KG-specific property
    such as dblp:title answers in seconds.
    """
    candidates = list(LABEL_PROPERTY_CANDIDATES)
    for item in (properties or []):
        local = split_namespace(item["uri"])[1].lower()
        if local in LABEL_LOCAL_NAMES and item["uri"] not in candidates:
            candidates.append(item["uri"])

    found = []
    for prop in candidates:
        bindings, error = _ask(
            endpoint, f"SELECT ?o WHERE {{ ?s <{prop}> ?o }} LIMIT 1", budget, timeout=8)
        if error is None and bindings:
            found.append(prop)
    return found


def fetch_labels(endpoint: str, uris: list, label_properties: list, budget: _Budget) -> dict:
    """Labels for the sampled vocabulary, in one VALUES query per label property."""
    labels = {}
    if not uris or not label_properties:
        return labels
    values = " ".join(f"<{u}>" for u in uris[:100])
    for prop in label_properties[:2]:
        query = f"""SELECT ?s ?l WHERE {{
  VALUES ?s {{ {values} }}
  ?s <{prop}> ?l .
}} LIMIT {len(uris[:100]) * 2}"""
        bindings, error = _ask(endpoint, query, budget, timeout=15)
        if error is not None:
            continue
        for b in bindings:
            uri, label = b["s"]["value"], b["l"]
            if uri in labels:
                continue
            # prefer English when the endpoint returns several languages
            if label.get("xml:lang") in (None, "", "en") or uri not in labels:
                labels[uri] = label["value"]
    return labels


def split_namespace(uri: str):
    """Split a URI into (namespace, local name) at the last # or /."""
    match = re.match(r"^(.*[#/])([^#/]+)$", uri)
    return (match.group(1), match.group(2)) if match else (uri, "")


def derive_prefixes(uris: list) -> list:
    """
    Namespace declarations for the most frequent namespaces of the sampled
    vocabulary, in the {name: "PREFIX name: <iri>"} shape the agents inject.
    """
    counts = Counter(split_namespace(u)[0] for u in uris)
    prefixes, used, generated = [], set(), 0
    for namespace, _ in counts.most_common(25):
        if not namespace.startswith("http"):
            continue
        name = WELL_KNOWN_PREFIXES.get(namespace)
        if name is None:
            # a readable name from the namespace itself, else ns1, ns2, …
            candidate = re.sub(r"[^a-z0-9]", "", namespace.rstrip("#/").split("/")[-1].lower())[:12]
            if not candidate or candidate in used or candidate[0].isdigit():
                generated += 1
                candidate = f"ns{generated}"
            name = candidate
        if name in used:
            continue
        used.add(name)
        prefixes.append({name: f"PREFIX {name}: <{namespace}>"})
    return prefixes


def detect_dialect(endpoint: str, namespaces: list) -> list:
    """Dialect notes worth telling the LLM about, derived from host and vocabulary."""
    notes = []
    host = (urlparse(endpoint).hostname or "").lower()
    joined = " ".join(namespaces)
    if "wikidata" in host or "wikidata.org" in joined:
        notes.append(DIALECT_NOTES["wikidata"])
    if "freebase" in joined:
        notes.append(DIALECT_NOTES["freebase"])
    return notes


def build_profile(endpoint: str, budget_s: int = TOTAL_BUDGET_S) -> dict:
    """Profile an endpoint online. Always returns a profile, however partial."""
    budget = _Budget(budget_s)
    t0 = time.time()
    profile = {
        "endpoint": endpoint,
        "built": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "reachable": False,
        "fulltext": [],
        "label_properties": [],
        "classes": [],
        "properties": [],
        "prefixes": [],
        "dialect_notes": [],
        "errors": [],
    }

    bindings, error = _ask(endpoint, "SELECT ?s WHERE { ?s ?p ?o } LIMIT 1", budget)
    if error is not None:
        profile["errors"].append(f"reachability: {error}")
        profile["duration_s"] = round(time.time() - t0, 2)
        return profile
    profile["reachable"] = True

    profile["fulltext"] = detect_fulltext(endpoint, budget)
    classes, class_strategy = sample_classes(endpoint, budget)
    properties, property_strategy = sample_properties(endpoint, budget)
    profile["sampling"] = {"classes": class_strategy, "properties": property_strategy}
    # after sampling, so the graph's own naming properties can be considered
    profile["label_properties"] = detect_label_properties(endpoint, budget, properties)

    labels = fetch_labels(
        endpoint,
        [c["uri"] for c in classes[:40]] + [p["uri"] for p in properties[:60]],
        profile["label_properties"], budget)
    for item in classes + properties:
        item["label"] = labels.get(item["uri"]) or split_namespace(item["uri"])[1]

    profile["classes"] = classes
    profile["properties"] = properties
    all_uris = [c["uri"] for c in classes] + [p["uri"] for p in properties]
    profile["prefixes"] = derive_prefixes(all_uris)
    profile["dialect_notes"] = detect_dialect(
        endpoint, [split_namespace(u)[0] for u in all_uris])
    if not classes and not properties:
        profile["errors"].append("vocabulary sampling returned nothing")
    profile["duration_s"] = round(time.time() - t0, 2)
    return profile


def get_profile(endpoint: str, refresh: bool = False, budget_s: int = TOTAL_BUDGET_S) -> dict:
    """Cached profile for an endpoint; profiles it on first contact."""
    path = _cache_path(endpoint)
    if not refresh and os.path.exists(path):
        try:
            with open(path, encoding="utf-8") as f:
                return json.load(f)
        except Exception as e:
            logging.warning("kg_profile: unreadable cache %s (%s), reprofiling", path, e)

    profile = build_profile(endpoint, budget_s=budget_s)
    os.makedirs(PROFILE_DIR, exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(profile, f, indent=1, ensure_ascii=False)
    os.replace(tmp, path)
    return profile


def summarize(profile: dict) -> str:
    """One-screen human summary (also used by the CLI)."""
    lines = [
        f"endpoint      : {profile['endpoint']}",
        f"reachable     : {profile['reachable']}  ({profile.get('duration_s')} s)",
        f"full-text     : {', '.join(profile['fulltext']) or 'none detected'}",
        f"label props   : {', '.join(p.split('/')[-1].split('#')[-1] for p in profile['label_properties']) or 'none'}",
        f"classes       : {len(profile['classes'])} (via {profile.get('sampling', {}).get('classes', '?')})",
        f"properties    : {len(profile['properties'])} (via {profile.get('sampling', {}).get('properties', '?')})",
        f"prefixes      : {', '.join(list(p)[0] for p in profile['prefixes']) or 'none'}",
    ]
    if profile["dialect_notes"]:
        lines.append(f"dialect       : {profile['dialect_notes'][0][:70]}…")
    if profile["errors"]:
        lines.append(f"errors        : {'; '.join(e[:90] for e in profile['errors'])}")
    for item in profile["classes"][:5]:
        lines.append(f"  class  {item['label']}  <{item['uri']}>")
    for item in profile["properties"][:5]:
        lines.append(f"  prop   {item['label']}  <{item['uri']}>")
    return "\n".join(lines)


def main():
    import argparse

    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("endpoint")
    ap.add_argument("--refresh", action="store_true", help="ignore any cached profile")
    ap.add_argument("--budget", type=int, default=TOTAL_BUDGET_S,
                    help=f"wall-clock budget in seconds (default {TOTAL_BUDGET_S})")
    args = ap.parse_args()

    print(summarize(get_profile(args.endpoint, refresh=args.refresh, budget_s=args.budget)))
    print(f"cached at {_cache_path(args.endpoint)}")


if __name__ == "__main__":
    main()
