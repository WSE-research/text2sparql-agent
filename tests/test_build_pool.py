import pytest

from experiments.build_experience_pool import (
    dblp_quad_to_icl, prepared_to_icl, qald_to_icl)


def test_prepared_to_icl_takes_the_requested_language():
    prepared = {"questions": [
        {"texts": {"en": "who?", "de": "wer?"}, "gold_sparql": "SELECT ?a WHERE {}"},
        {"texts": {"de": "nur deutsch"}, "gold_sparql": "SELECT ?b WHERE {}"},
    ]}
    assert prepared_to_icl(prepared, lang="en") == [
        {"question": "who?", "sparql": "SELECT ?a WHERE {}"}]
    assert len(prepared_to_icl(prepared, lang="de")) == 2


def test_prepared_to_icl_skips_incomplete_entries():
    prepared = {"questions": [
        {"texts": {"en": "no query"}},
        {"gold_sparql": "SELECT ?a WHERE {}"},
    ]}
    assert prepared_to_icl(prepared) == []


def test_dblp_quad_to_icl_reads_the_nested_shape():
    data = {"questions": [
        {"question": {"string": "Papers by X?"},
         "query": {"sparql": "  SELECT ?p WHERE {}  "}},
        {"question": {"string": "incomplete"}},
    ]}
    assert dblp_quad_to_icl(data) == [
        {"question": "Papers by X?", "sparql": "SELECT ?p WHERE {}"}]


def test_qald_to_icl_still_works():
    qald = {"questions": [
        {"question": [{"language": "en", "string": "who?"}],
         "query": {"sparql": "SELECT ?a WHERE {}"}},
    ]}
    assert qald_to_icl(qald) == [{"question": "who?", "sparql": "SELECT ?a WHERE {}"}]


from experiments.text_utils import decode_escapes


def test_decode_escapes_repairs_double_escaped_text():
    assert decode_escapes("Rodr\\u00EDguez, S.") == "Rodríguez, S."
    assert decode_escapes("Jos\\u00E9 Joaqu\\u00EDn Bernal") == "José Joaquín Bernal"


def test_decode_escapes_leaves_clean_text_alone():
    assert decode_escapes("Andreas Both") == "Andreas Both"
    assert decode_escapes("") == ""
    assert decode_escapes(None) is None


def test_decode_escapes_keeps_other_backslashes():
    assert decode_escapes("a\\nb") == "a\\nb"


def test_dblp_quad_conversion_decodes_the_published_escapes():
    data = {"questions": [{"question": {"string": "Papers by M\\u00FCller?"},
                           "query": {"sparql": "SELECT ?p WHERE {}"}}]}
    assert dblp_quad_to_icl(data)[0]["question"] == "Papers by Müller?"
