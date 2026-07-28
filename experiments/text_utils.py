"""Shared text repairs applied when importing benchmark data."""
import re

_ESCAPE = re.compile(r"\\u[0-9a-fA-F]{4}")


def decode_escapes(text: str) -> str:
    r"""
    Turn literal ``\uXXXX`` sequences back into the characters they denote.

    Some published datasets were serialized twice, so a name arrives as the
    seven characters ``í`` rather than as ``í``. DBLP-QuAD is one: 5.3% of
    its test questions and 4.3% of its train split are affected. Asked
    verbatim, such a question cannot be answered at all -- no entity linker
    matches "Rodríguez" against a knowledge graph containing
    "Rodríguez" -- so the questions are silently unanswerable and drag the
    measured score down for a reason that has nothing to do with the agent.

    Only the escape sequences are decoded; the rest of the string is left
    untouched, so a genuine backslash elsewhere survives.
    """
    if not text:
        return text
    return _ESCAPE.sub(lambda m: m.group(0).encode("ascii").decode("unicode_escape"), text)
