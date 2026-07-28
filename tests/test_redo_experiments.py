import json

from experiments import redo_experiments


def write_dataset(directory, name, agent, endpoint="http://ex.org/sparql", langs=("en",)):
    payload = {
        "name": name,
        "dataset_id": f"urn:test:{name}",
        "endpoint": endpoint,
        "agent": agent,
        "questions": [{"id": "1", "texts": {l: "q?" for l in langs},
                       "gold_sparql": "SELECT ?s WHERE { ?s ?p ?o }"}],
    }
    (directory / f"{name}.json").write_text(json.dumps(payload), encoding="utf-8")


def test_a_dataset_without_an_agent_is_listed_as_generic(monkeypatch, tmp_path):
    """A generically served dataset has agent=null, which must not break the runner."""
    write_dataset(tmp_path, "dblpquad", agent=None)
    write_dataset(tmp_path, "db26", agent="dbpedia", langs=("en", "es"))
    monkeypatch.setattr(redo_experiments, "PREPARED_DIR", str(tmp_path))

    available = redo_experiments.load_prepared_datasets()

    assert available["dblpquad"]["agent"] == "generic"
    assert available["db26"]["agent"] == "dbpedia"
    # the listing formats the agent as a fixed-width string; None would raise
    for name, meta in available.items():
        assert f"{meta['agent']:9s}".strip()


def test_prepared_datasets_expose_their_endpoint_and_languages(monkeypatch, tmp_path):
    write_dataset(tmp_path, "qald", agent="wikidata",
                  endpoint="https://query.wikidata.org/sparql", langs=("de", "en"))
    monkeypatch.setattr(redo_experiments, "PREPARED_DIR", str(tmp_path))

    meta = redo_experiments.load_prepared_datasets()["qald"]

    assert meta["endpoint"] == "https://query.wikidata.org/sparql"
    assert meta["langs"] == ["de", "en"]
    assert meta["n"] == 1


def test_every_shipped_prepared_dataset_can_be_listed():
    """Guards the real data/evaluation/prepared/ directory against the same break."""
    for name, meta in redo_experiments.load_prepared_datasets().items():
        assert meta["agent"], name
        assert f"  {name:14s} agent={meta['agent']:9s} {meta['n']:4d}"
