import os
import json
import logging
import requests
import ast

from typing import List

from pydantic import BaseModel, Field, model_validator
from langchain.tools import tool



logging.basicConfig(format='%(asctime)s - %(message)s', level=logging.INFO)
logging.getLogger().setLevel(logging.INFO)

KNOWN_EAT_MAPPINGS = [
    ["http://www.w3.org/2001/XMLSchema#integer", "integer"],
    ["http://www.w3.org/2001/XMLSchema#boolean", "boolean"],
    ["http://www.w3.org/2001/XMLSchema#date", "date"],
    ["http://www.w3.org/2001/XMLSchema#dateTime", "dateTime"],
    ["http://www.w3.org/2001/XMLSchema#time", "time"],
    ["http://www.w3.org/2001/XMLSchema#string", "string", "literal"],
    ["http://www.w3.org/2001/XMLSchema#anyURI", "uri", "resource", "http://www.w3.org/2000/01/rdf-schema#Resource",
        "http://www.w3.org/2000/01/rdf-schema#List", "http://www.w3.org/2000/01/rdf-schema#Container", "http://www.w3.org/2000/01/rdf-schema#Collection", "http://www.w3.org/2000/01/rdf-schema#Bag", "http://www.w3.org/2000/01/rdf-schema#Set"],
    ["http://www.w3.org/2001/XMLSchema#double", "http://www.w3.org/2001/XMLSchema#decimal",
        "http://www.w3.org/2001/XMLSchema#float", "double", "decimal", "float"],
]


def eat_group(type_uri: str):
    """
    The equivalence group a type name belongs to, or None if unknown.

    Groups collapse the spellings that mean the same thing (xsd:string and
    "literal", the several rdfs container types and "uri"), so a predicted
    type and an observed one can be compared without string equality.
    """
    if not type_uri:
        return None
    needle = str(type_uri).strip()
    for index, group in enumerate(KNOWN_EAT_MAPPINGS):
        if needle in group:
            return index
    return None


def result_answer_type(result: dict):
    """
    The type actually returned by an executed query, in EAT vocabulary.

    Returns a type name comparable via eat_group(), or None when the result
    carries no usable evidence (no rows, or an unrecognized shape).
    """
    if not isinstance(result, dict):
        return None
    if "boolean" in result:
        return "boolean"
    bindings = result.get("results", {}).get("bindings") or []
    if not bindings:
        return None
    # judge by the first bound value of the first row
    for value in bindings[0].values():
        if not isinstance(value, dict):
            continue
        if value.get("type") == "uri":
            return "uri"
        datatype = value.get("datatype")
        if datatype:
            return datatype
        return "literal"
    return None


class Plan(BaseModel):
    """Plan to follow in future"""

    steps: List[str] = Field(
        description="different steps to follow, should be in sorted order"
    )

    @model_validator(mode="before")
    @classmethod
    def _accept_plan_key(cls, data):
        """
        Accept the key the planner prompts actually ask for.

        Every prompt module instructs the model to answer with
        {"plan": [...]}, while this schema calls the field `steps`. Models
        follow the prompt, so the plan would fail validation and the agent
        would silently fall back to a single-step plan.
        """
        if isinstance(data, dict) and "steps" not in data and "plan" in data:
            data = {**data, "steps": data["plan"]}
        return data
    
class NELInput(BaseModel):
    ne_list: list = Field(description="should be a list of named entities (strings) to be linked to Knowledge Graph URIs")

class RELInput(BaseModel):
    rel_list: list = Field(description="should be a list of relations (strings) to be linked to the Knowledge Graph  URIs")

class ExpectedAnswerType(BaseModel):
    """The type of answer a question asks for."""

    eat: str = Field(description="RDF datatype or resource type URI of the expected answer")
    confidence: float = Field(description="confidence between 0 and 1")

    @model_validator(mode="before")
    @classmethod
    def _unwrap(cls, data):
        """Accept the nested shape the few-shot examples demonstrate."""
        if isinstance(data, dict) and "eat" not in data:
            nested = data.get("expected_answer_type")
            if isinstance(nested, dict):
                return nested
        return data

def falcon_external(text: str):
    url = 'https://labs.tib.eu/falcon/falcon2/api'
    headers = {
        'Content-Type': 'application/json'
    }
    data = {
        'text': text,
    }
    params = {
        'mode': 'long',
        'db': '1'
    }

    response = requests.post(url, headers=headers, json=data, params=params, timeout=5)

    return response.json()

@tool("dbpedia_el", args_schema=NELInput)
def dbpedia_el(ne_list: list) -> list:
    """Performs entity linking to DBpedia based on the provided list of named entity strings. Returns list of dict with linking candidates: [{"label": "URI"}]"""
    nel_list = []
    N = 5
    for ne in ne_list[:N]:
        falcon_result = falcon_external(text=ne)
        entities = falcon_result.get("entities_dbpedia", [])
        relations = falcon_result.get("relations_dbpedia", [])
        nel_list += entities
        nel_list += relations
        
    return nel_list

def get_corporate_entities(query: str, is_relation: bool) -> list:
    """
    Make a GET request to the Corporate entity service and return the parsed response
    """
    try:
        base_url = os.environ.get("CORPORATE_SERVICE_BASE_URL", "http://141.57.8.18:9199")
        
        if is_relation:

            url = f"{base_url}/corporate/relations/?query={query}"
        else:
            url = f"{base_url}/corporate/entities/?query={query}"

        headers = {'accept': 'application/json'}
        response = requests.get(url, headers=headers)
        
        if response.status_code == 200:
            return response.json()[:3]
        else:
            logging.error(f"Error fetching entities: {response.status_code}")
            return []
    except Exception as e:
        logging.error(f"Exception in get_corporate_entities: {str(e)}")
        return []

@tool("corporate_el", args_schema=NELInput)
def el_corporate(ne_list: list) -> list:
    """Performs entity linking to Corporate based on the provided list of named entity strings. Returns list of dict with linking candidates: [{"label": "URI"}]"""
    nel_list = []
    N = 5
    for ne in ne_list[:N]:
        entities = get_corporate_entities(ne, False)
        for entity in entities:
            nel_list.append({
                "label": entity.get("label", ""),
                "uri": entity.get("uri", ""),
                "score": entity.get("score", 0),
                "extra_score": entity.get("extra_score", 0)
            })

    return nel_list

@tool("corporate_rel", args_schema=RELInput)
def rel_corporate(rel_list: list) -> list:
    """Performs relation linking to Corporate KG based on the provided list of relations strings. Returns list of dict with linking candidates: [{"label": "URI"}]"""
    nel_list = []
    N = 5
    for rel in rel_list[:N]:
        relations = get_corporate_entities(rel, True)
        for relation in relations:
            nel_list.append({
                "label": relation.get("label", ""),
                "uri": relation.get("uri", ""),
                "score": relation.get("score", 0),
                "extra_score": relation.get("extra_score", 0)
            })

    return nel_list

WIKIDATA_API_URL = "https://www.wikidata.org/w/api.php"
# the Wikimedia API policy asks clients to identify themselves
WIKIDATA_API_HEADERS = {"User-Agent": "mKGQAgent/0.1 (https://github.com/WSE-research/text2sparql-agent)"}

def search_wikidata(query: str, entity_type: str, lang: str = "en", limit: int = 3) -> list:
    """
    Search Wikidata items or properties by label via the wbsearchentities API.
    Returns a list of {"label", "description", "uri"} candidates; property URIs
    use the direct-claim (wdt:) namespace.
    """
    try:
        params = {
            "action": "wbsearchentities",
            "search": query,
            "format": "json",
            "language": lang,
            "uselang": lang,
            "type": entity_type,
            "limit": limit,
        }
        response = requests.get(WIKIDATA_API_URL, params=params, headers=WIKIDATA_API_HEADERS, timeout=20)
        candidates = []
        for entity in response.json().get("search", [])[:limit]:
            if entity_type == "property":
                uri = f"http://www.wikidata.org/prop/direct/{entity['id']}"
            else:
                uri = f"http://www.wikidata.org/entity/{entity['id']}"
            candidates.append({
                "label": entity.get("label", ""),
                "description": entity.get("description", ""),
                "uri": uri,
            })
        return candidates
    except Exception as e:
        logging.error(f"Exception in search_wikidata: {str(e)}")
        return []

@tool("wikidata_el", args_schema=NELInput)
def wikidata_el(ne_list: list) -> list:
    """Performs entity linking to Wikidata based on the provided list of named entity strings. Returns list of dict with linking candidates: [{"label", "description", "uri"}]"""
    nel_list = []
    N = 5
    for ne in ne_list[:N]:
        nel_list += search_wikidata(ne, entity_type="item")

    return nel_list

@tool("wikidata_rel", args_schema=RELInput)
def wikidata_rel(rel_list: list) -> list:
    """Performs relation linking to Wikidata properties based on the provided list of relation strings. Returns list of dict with linking candidates: [{"label", "description", "uri"}] where uri is the direct-claim (wdt:) property URI."""
    nel_list = []
    N = 5
    for rel in rel_list[:N]:
        nel_list += search_wikidata(rel, entity_type="property")

    return nel_list

def eat_json_answer_template(question, eat, confidence):
    return {
        "question": question,
        "expected_answer_type": {
            "eat": eat,
            "confidence": confidence
        }
    }

expected_answer_type_questions_and_expected_answer_types = [
    {"question": "Show me the birthday of Friedrich Schiller", "expected_answer_type": eat_json_answer_template(
        "Show me the birthday of Friedrich Schiller", "http://www.w3.org/2001/XMLSchema#date", 0.95)},
    {"question": "What is the capital of Germany?", "expected_answer_type": eat_json_answer_template(
        "What is the capital of Germany?", "http://www.w3.org/2000/01/rdf-schema#Resource", 0.95)},
    {"question": "What is the population of Berlin?", "expected_answer_type": eat_json_answer_template(
        "What is the population of Berlin?", "http://www.w3.org/2001/XMLSchema#integer", 0.95)},
    {"question": "What is the speed of light?", "expected_answer_type": eat_json_answer_template(
        "What is the speed of light?", "http://www.w3.org/2001/XMLSchema#decimal", 0.95)},
    {"question": "Is the capital of Germany Berlin?", "expected_answer_type": eat_json_answer_template(
        "Is the capital of Germany Berlin?", "http://www.w3.org/2001/XMLSchema#boolean", 0.95)},
]

def get_expected_answer_type(text, llm):
    """
    Perform Expected Answer Type (EAT) Analysis on the given text using a language model.
    Args:
        text (str): The input text to analyze for expected answer type.
    Returns:
        resource:datatype. If the response cannot be parsed as JSON, an empty list is returned.
    Example:
        >>> get_expected_answer_type("Show me the birthday of Friedrich Schiller")
        ["xsd:date"]
    Note:
        This function uses a language model to perform a EAT analysis and expects the model to return the recognized 
        expected answer type in a structured JSON format. If the response is not valid JSON, an error is logged and an empty list is returned.
    """

    # example_string = "Show me the birthday of Friedrich Schiller"
    # assistant_docstring = """["xsd:date"]"""

    logging.info(
        "get_expected_answer_type: Calling OpenAI API for question: '%s'", text)

    if text is None or text == "":
        logging.error("get_expected_answer_type: Text is None or empty")
        raise ValueError("Text is None or empty")

    messages = [
        (
            "system",
            """You are a Expected Answer Type Tool.
    Recognize named the expected answer type of the given question and output as RDF datatype and your confidence score.
    **Output ONLY the structured data.**
    Below is a text for you to analyze."""
        ),
        (
            "human", 
            expected_answer_type_questions_and_expected_answer_types[0]["question"]
        ),
        (
            "assistant",
            f"{expected_answer_type_questions_and_expected_answer_types[0]['expected_answer_type']}"
        ),
        (
            "human",
            expected_answer_type_questions_and_expected_answer_types[1]["question"]
        ),
        (
            "assistant",
            f"{expected_answer_type_questions_and_expected_answer_types[1]['expected_answer_type']}"
        ),
        (
            "human", 
            expected_answer_type_questions_and_expected_answer_types[2]["question"]
        ),
        (
            "assistant",
            f"{expected_answer_type_questions_and_expected_answer_types[2]['expected_answer_type']}"
        ),
        (
            "human", 
            text
        )
    ]

    # structured output rather than parsing free-form text: the answer type
    # gates a repair round, so it has to be reliable
    prediction = llm.with_structured_output(ExpectedAnswerType).invoke(messages)
    logging.info("LLM EAT result for question '%s': %s / %s",
                 text, prediction.eat, prediction.confidence)
    return eat_json_answer_template(text, prediction.eat, prediction.confidence)
