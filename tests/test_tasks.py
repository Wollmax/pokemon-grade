"""Юнит-тесты для CLI-трекера задач scripts/tasks.py (без реальной БД)."""

from __future__ import annotations

from typing import Any

from scripts.tasks import (
    TaskRecord,
    claim_task,
    format_tasks_table,
    list_tasks,
    release_task,
    set_task_status,
)


class _FakeCursor:
    def __init__(self, responses: list[tuple[str, Any]]) -> None:
        self._responses = list(responses)
        self.executed: list[tuple[str, Any]] = []
        self.rowcount = 0
        self._current: Any = None

    def __enter__(self) -> _FakeCursor:
        return self

    def __exit__(self, *args: object) -> None:
        return None

    def execute(self, sql: str, params: Any = None) -> None:
        self.executed.append((sql, params))
        if self._responses:
            kind, value = self._responses.pop(0)
            self._current = value
            if kind == "rowcount":
                self.rowcount = int(value)
        else:
            self._current = None

    def fetchone(self) -> Any:
        return self._current

    def fetchall(self) -> list[Any]:
        return list(self._current or [])


class _FakeConn:
    def __init__(self, responses: list[tuple[str, Any]]) -> None:
        self.cursor_obj = _FakeCursor(responses)
        self.committed = False
        self.rolled_back = False

    def cursor(self) -> _FakeCursor:
        return self.cursor_obj

    def commit(self) -> None:
        self.committed = True

    def rollback(self) -> None:
        self.rolled_back = True


def test_claim_task_success() -> None:
    conn = _FakeConn([("one", ("phase1-blur", "Фильтр Лапласиана"))])
    ok, msg = claim_task(conn, "phase1-blur", claimed_by="worker", branch="ml/blur")
    assert ok is True
    assert "[CLAIMED]" in msg
    assert conn.committed is True
    assert conn.rolled_back is False


def test_claim_task_conflict_when_already_taken() -> None:
    conn = _FakeConn(
        [
            ("one", None),
            ("one", ("in_progress", "worker_pc", "ml/blur")),
        ]
    )
    ok, msg = claim_task(conn, "phase1-blur", claimed_by="lead", branch="feat/blur")
    assert ok is False
    assert "[CONFLICT]" in msg
    assert "worker_pc" in msg
    assert conn.rolled_back is True
    assert conn.committed is False


def test_claim_task_not_found() -> None:
    conn = _FakeConn([("one", None), ("one", None)])
    ok, msg = claim_task(conn, "unknown-id", claimed_by="lead", branch="feat/x")
    assert ok is False
    assert "[ERROR]" in msg
    assert conn.rolled_back is True


def test_release_and_status_transitions() -> None:
    conn_rel = _FakeConn([("one", ("phase1-blur",))])
    ok_rel, msg_rel = release_task(conn_rel, "phase1-blur")
    assert ok_rel is True
    assert "[RELEASED]" in msg_rel
    assert conn_rel.committed is True

    conn_done = _FakeConn([("one", ("phase1-blur",))])
    ok_done, msg_done = set_task_status(conn_done, "phase1-blur", status="done", notes="PR #12")
    assert ok_done is True
    assert "status=done" in msg_done
    assert conn_done.committed is True


def test_list_tasks_and_format() -> None:
    conn = _FakeConn(
        [
            (
                "all",
                [
                    (
                        "t1",
                        "Фаза 1",
                        "Задача 1",
                        "worker",
                        "in_progress",
                        "worker_pc",
                        "ml/t1",
                        None,
                    ),
                    ("t2", "Фаза 1", "Задача 2", "lead", "todo", None, None, None),
                ],
            )
        ]
    )
    tasks = list_tasks(conn, status="todo")
    assert len(tasks) == 2
    assert isinstance(tasks[0], TaskRecord)
    table = format_tasks_table(tasks)
    assert "`t1`" in table
    assert "`ml/t1`" in table
    assert "Задача 2" in table
