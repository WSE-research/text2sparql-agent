import pytest

from services.llm_utils import (
    ExpectedAnswerType, Plan, eat_group, get_expected_answer_type, result_answer_type)


# --- Plan: the schema the planner's structured output is validated against ---

def test_plan_accepts_the_steps_key():
    assert Plan.model_validate({"steps": ["a", "b"]}).steps == ["a", "b"]


def test_plan_accepts_the_plan_key_the_prompts_ask_for():
    # every planner prompt instructs {"plan": [...]}, so the model must accept it
    assert Plan.model_validate({"plan": ["a", "b"]}).steps == ["a", "b"]


def test_plan_prefers_steps_when_both_are_present():
    assert Plan.model_validate({"steps": ["right"], "plan": ["wrong"]}).steps == ["right"]


def test_plan_still_rejects_a_missing_list():
    with pytest.raises(Exception):
        Plan.model_validate({"something_else": ["a"]})


# --- answer types: predicted vs. observed ---

def test_eat_group_collapses_equivalent_spellings():
    assert eat_group("literal") == eat_group("http://www.w3.org/2001/XMLSchema#string")
    assert eat_group("uri") == eat_group("http://www.w3.org/2000/01/rdf-schema#Resource")
    assert eat_group("float") == eat_group("http://www.w3.org/2001/XMLSchema#decimal")


def test_eat_group_separates_different_types():
    assert eat_group("boolean") != eat_group("integer")
    assert eat_group("uri") != eat_group("literal")


def test_eat_group_is_none_for_unknown_types():
    assert eat_group("http://example.org/MadeUp") is None
    assert eat_group(None) is None


def test_result_answer_type_reads_a_uri_binding():
    result = {"results": {"bindings": [{"x": {"type": "uri", "value": "http://ex.org/a"}}]}}
    assert result_answer_type(result) == "uri"


def test_result_answer_type_reads_a_typed_literal():
    result = {"results": {"bindings": [
        {"n": {"type": "literal", "value": "42",
               "datatype": "http://www.w3.org/2001/XMLSchema#integer"}}]}}
    assert eat_group(result_answer_type(result)) == eat_group("integer")


def test_result_answer_type_reads_a_plain_literal_and_a_boolean():
    assert result_answer_type({"results": {"bindings": [
        {"l": {"type": "literal", "value": "Berlin"}}]}}) == "literal"
    assert result_answer_type({"boolean": True}) == "boolean"


def test_result_answer_type_has_no_evidence_without_rows():
    assert result_answer_type({"results": {"bindings": []}}) is None
    assert result_answer_type(None) is None


# --- expected-answer-type prediction ---

class _FakeStructuredLLM:
    """Stands in for a chat model bound to a structured-output schema."""

    def __init__(self, prediction):
        self.prediction = prediction
        self.schema = None

    def with_structured_output(self, schema):
        self.schema = schema
        return self

    def invoke(self, messages):
        return self.prediction


def test_expected_answer_type_uses_structured_output():
    llm = _FakeStructuredLLM(ExpectedAnswerType(
        eat="http://www.w3.org/2001/XMLSchema#date", confidence=0.9))

    result = get_expected_answer_type("When was Schiller born?", llm)

    assert llm.schema is ExpectedAnswerType
    assert result["expected_answer_type"]["eat"] == "http://www.w3.org/2001/XMLSchema#date"
    assert result["expected_answer_type"]["confidence"] == 0.9
    assert result["question"] == "When was Schiller born?"


def test_expected_answer_type_model_accepts_the_nested_example_shape():
    nested = {"question": "q", "expected_answer_type": {"eat": "boolean", "confidence": 0.7}}
    assert ExpectedAnswerType.model_validate(nested).eat == "boolean"


def test_expected_answer_type_rejects_empty_input():
    with pytest.raises(ValueError):
        get_expected_answer_type("", _FakeStructuredLLM(None))
