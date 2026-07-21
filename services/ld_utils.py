from SPARQLWrapper import SPARQLWrapper, JSON
from rdflib.plugins.sparql.parser import parseQuery


# Default prefix declarations injected into generated queries when the agent
# does not declare its own (see LLMAgentBase.sparql_prefixes). Kept as the
# combined DBpedia + corporate list for backward compatibility; agents for new
# knowledge graphs should pass their own KG-specific list instead of
# extending this one.
prefixes_list = [
    {"rdf": "PREFIX rdf: <http://www.w3.org/1999/02/22-rdf-syntax-ns#>"},
    {"rdfs": "PREFIX rdfs: <http://www.w3.org/2000/01/rdf-schema#>"},
    {"foaf": "PREFIX foaf: <http://xmlns.com/foaf/0.1/>"},
    {"schema": "PREFIX schema: <http://schema.org/>"},
    {"skos": "PREFIX skos: <http://www.w3.org/2004/02/skos/core#>"},
    {"xsd": "PREFIX xsd: <http://www.w3.org/2001/XMLSchema#>"},
    {"pv": "PREFIX pv: <http://ld.company.org/prod-vocab/>"},
    {"ecc": "PREFIX ecc: <https://ns.eccenca.com/>"},
    {"void": "PREFIX void: <http://rdfs.org/ns/void#>"},
    {"vann": "PREFIX vann: <http://purl.org/vocab/vann/>"},
    {"dbp": "PREFIX dbp: <http://dbpedia.org/property/>"},
    {"dbo": "PREFIX dbo: <http://dbpedia.org/ontology/>"},
    {"dbr": "PREFIX dbr: <http://dbpedia.org/resource/>"},
]


def extract_code_blocks(text):
    import re
    pattern = r'```sparql(.*?)```'
    code_blocks = re.findall(pattern, text, re.DOTALL)

    if len(code_blocks) > 0:
        return code_blocks
    else:
        pattern = r'```(.*?)```'
        code_blocks = re.findall(pattern, text, re.DOTALL)
        return code_blocks


def add_missing_prefixes(query: str, prefixes: list):
    """Prepend every prefix declaration from `prefixes` that the query does not declare itself."""
    parse_object = parseQuery(query)
    query_prefixes = [prefix.prefix for prefix in parse_object[0]] if len(parse_object[0]) > 0 else []
    missing = [list(pref.values())[0] for pref in prefixes if list(pref.keys())[0] not in query_prefixes]
    if len(missing) > 0:
        query = '\n'.join(missing) + '\n' + query
    return query


def post_process(result, prefixes: list = None):
    blocks = extract_code_blocks(result)
    if len(blocks) > 0:
        query = blocks[0].strip()
    else:
        query = result.strip()

    return add_missing_prefixes(query, prefixes if prefixes is not None else prefixes_list)


def execute(query: str, endpoint_url: str, prefixes: list = None):
    try:
        query = post_process(query, prefixes=prefixes)

        sparql = SPARQLWrapper(endpoint_url)
        sparql.timeout = 5
        sparql.setQuery(query)
        sparql.setReturnFormat(JSON)
        response = sparql.query().convert()
        return response
    except Exception as e:
        e = str(e)
        print(e)
        if 'MalformedQueryException' in e or 'bad formed' in e:
            return {'error': str(e)}
        return  {'error': str(e)}
