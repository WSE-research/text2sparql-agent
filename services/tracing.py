import json
import os
import time


def trace_event(payload: dict):
    """
    Append one JSON line to the file named by EXP_TRACE_FILE (tasks.md T2.4).
    No-op when the variable is unset. Never raises: tracing must not break
    question answering.
    """
    path = os.environ.get("EXP_TRACE_FILE")
    if not path:
        return
    try:
        line = json.dumps({"ts": time.time(), **payload}, ensure_ascii=False, default=str)
        with open(path, "a", encoding="utf-8") as f:
            f.write(line + "\n")
    except Exception:
        pass
