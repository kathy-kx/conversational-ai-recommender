"""
Session store abstraction.

Currently backed by an in-process dict — sessions are lost on restart and
not shared across multiple worker processes.

To switch to Redis: replace the three functions below with redis calls;
all callers remain unchanged.
"""

_store: dict = {}


def get(session_id: str) -> dict:
    return _store.get(session_id, {})


def save(session_id: str, data: dict) -> None:
    _store[session_id] = data


def delete(session_id: str) -> None:
    _store.pop(session_id, None)
