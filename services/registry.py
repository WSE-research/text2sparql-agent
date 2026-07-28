"""
Dataset registry (implementation plan WP1).

Replaces the hardcoded dataset-id -> agent-class dict with a declarative
`data/datasets.yaml`, so a knowledge graph can be added without touching any
code -- and so a dataset that is not registered at all can still be served,
as long as the request supplies an endpoint.
"""
import logging
import os

import yaml

REGISTRY_PATH = os.path.join("data", "datasets.yaml")


def load_registry(path: str = None) -> dict:
    """Dataset id -> entry ({endpoint, agent, icl}); empty when no registry exists."""
    path = path or REGISTRY_PATH
    if not os.path.exists(path):
        logging.warning("registry: %s not found, only endpoint-carrying requests "
                        "can be served", path)
        return {}
    with open(path, encoding="utf-8") as f:
        content = yaml.safe_load(f) or {}
    datasets = content.get("datasets") or {}
    for dataset_id, entry in datasets.items():
        if not isinstance(entry, dict):
            raise ValueError(f"registry: entry for '{dataset_id}' must be a mapping")
        if not entry.get("endpoint"):
            raise ValueError(f"registry: entry for '{dataset_id}' has no endpoint")
    return datasets


def resolve(dataset: str, endpoint: str = None, registry: dict = None) -> dict:
    """
    Decide how to serve a request.

    Returns {"endpoint", "agent", "icl", "known"} or None when the dataset is
    unknown *and* no endpoint was supplied -- the only case the API can still
    reject.

    An explicit endpoint always wins over the registered one, so a dataset can
    be pointed at a mirror or, as Spider4SPARQL needs, at a different endpoint
    per question. It does not change *which* agent serves the dataset: the
    dataset id says what the data is, the endpoint only says where it is
    served. A genuinely different knowledge graph is addressed with a
    different -- or simply unregistered -- dataset id, which the generic agent
    serves.
    """
    registry = registry if registry is not None else load_registry()
    entry = registry.get(dataset)

    if entry is None:
        if not endpoint:
            return None
        return {"endpoint": endpoint, "agent": None, "icl": None, "known": False}

    return {
        "endpoint": endpoint or entry["endpoint"],
        "agent": entry.get("agent"),
        "icl": entry.get("icl"),
        "known": True,
    }
