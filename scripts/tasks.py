"""CLI-трекер задач в Supabase/PostgreSQL для координации параллельных агентов."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from backend.app.db import get_db_connection  # noqa: E402

VALID_ROLES = ("lead", "worker", "any")
VALID_STATUSES = ("todo", "in_progress", "review", "done")

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS agent_tasks (
    id          TEXT PRIMARY KEY,
    phase       TEXT NOT NULL,
    title       TEXT NOT NULL,
    owner_role  TEXT NOT NULL CHECK (owner_role IN ('lead', 'worker', 'any')),
    status      TEXT NOT NULL DEFAULT 'todo'
                CHECK (status IN ('todo', 'in_progress', 'review', 'done')),
    claimed_by  TEXT,
    branch      TEXT,
    notes       TEXT,
    claimed_at  TIMESTAMPTZ,
    done_at     TIMESTAMPTZ,
    created_at  TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at  TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_agent_tasks_status
    ON agent_tasks (status, owner_role);
"""


@dataclass(frozen=True)
class TaskRecord:
    """Представление задачи из таблицы `agent_tasks`."""

    id: str
    phase: str
    title: str
    owner_role: str
    status: str
    claimed_by: str | None = None
    branch: str | None = None
    notes: str | None = None


SEED_TASKS: tuple[TaskRecord, ...] = (
    TaskRecord(
        id="phase1-datasets-download",
        phase="Фаза 1",
        title="Скачать стартовые открытые датасеты (Roboflow / Kaggle) и проверить качество",
        owner_role="worker",
        status="todo",
    ),
    TaskRecord(
        id="phase1-laplacian-filter",
        phase="Фаза 1",
        title="Написать скрипт фильтрации смазанных фото (Лапласиан) в ml/data/",
        owner_role="worker",
        status="todo",
    ),
    TaskRecord(
        id="phase1-cards-catalog-dinov2",
        phase="Фаза 1",
        title="Скрипт наполнения cards_catalog и генерации эмбеддингов DINOv2",
        owner_role="lead",
        status="todo",
    ),
)


def ensure_table(conn: Any) -> None:
    """Создает таблицу `agent_tasks` и индекс, если их еще нет."""
    with conn.cursor() as cur:
        cur.execute(SCHEMA_SQL)
    conn.commit()


def seed_tasks(conn: Any, tasks: Sequence[TaskRecord] = SEED_TASKS) -> int:
    """Добавляет стартовые задачи (пропускает уже существующие по `id`)."""
    inserted = 0
    with conn.cursor() as cur:
        for task in tasks:
            cur.execute(
                """
                INSERT INTO agent_tasks (id, phase, title, owner_role, status)
                VALUES (%s, %s, %s, %s, %s)
                ON CONFLICT (id) DO NOTHING
                """,
                (task.id, task.phase, task.title, task.owner_role, task.status),
            )
            inserted += cur.rowcount or 0
    conn.commit()
    return inserted


def list_tasks(
    conn: Any,
    status: str | None = None,
    owner_role: str | None = None,
) -> list[TaskRecord]:
    """Возвращает список задач с опциональной фильтрацией по статусу и роли."""
    clauses: list[str] = []
    params: list[Any] = []
    if status is not None:
        clauses.append("status = %s")
        params.append(status)
    if owner_role is not None:
        clauses.append("owner_role = %s")
        params.append(owner_role)

    where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
    query = f"""
        SELECT id, phase, title, owner_role, status, claimed_by, branch, notes
        FROM agent_tasks
        {where_sql}
        ORDER BY
            CASE status
                WHEN 'in_progress' THEN 1
                WHEN 'review' THEN 2
                WHEN 'todo' THEN 3
                ELSE 4
            END,
            created_at ASC,
            id ASC
    """
    with conn.cursor() as cur:
        cur.execute(query, params)
        rows = cur.fetchall()
    return [
        TaskRecord(
            id=str(row[0]),
            phase=str(row[1]),
            title=str(row[2]),
            owner_role=str(row[3]),
            status=str(row[4]),
            claimed_by=str(row[5]) if row[5] is not None else None,
            branch=str(row[6]) if row[6] is not None else None,
            notes=str(row[7]) if row[7] is not None else None,
        )
        for row in rows
    ]


def add_task(
    conn: Any,
    task_id: str,
    title: str,
    owner_role: str,
    phase: str = "Фаза 1",
    status: str = "todo",
) -> None:
    """Создает новую задачу в `agent_tasks`."""
    with conn.cursor() as cur:
        cur.execute(
            """
            INSERT INTO agent_tasks (id, phase, title, owner_role, status)
            VALUES (%s, %s, %s, %s, %s)
            """,
            (task_id, phase, title, owner_role, status),
        )
    conn.commit()


def claim_task(
    conn: Any,
    task_id: str,
    claimed_by: str,
    branch: str,
) -> tuple[bool, str]:
    """Атомарно бронирует задачу со статусом `todo`."""
    with conn.cursor() as cur:
        cur.execute(
            """
            UPDATE agent_tasks
            SET status = 'in_progress',
                claimed_by = %s,
                branch = %s,
                claimed_at = NOW(),
                updated_at = NOW()
            WHERE id = %s AND status = 'todo'
            RETURNING id, title
            """,
            (claimed_by, branch, task_id),
        )
        updated = cur.fetchone()
        if updated is not None:
            conn.commit()
            return True, f"[CLAIMED] {updated[0]} -> {claimed_by} ({branch}): {updated[1]}"

        cur.execute(
            "SELECT status, claimed_by, branch FROM agent_tasks WHERE id = %s",
            (task_id,),
        )
        existing = cur.fetchone()
    conn.rollback()

    if existing is None:
        return False, f"[ERROR] Задача '{task_id}' не найдена в agent_tasks."
    cur_status, cur_by, cur_branch = existing
    return (
        False,
        f"[CONFLICT] Задача '{task_id}' уже недоступна "
        f"(status={cur_status}, claimed_by={cur_by or '-'}, branch={cur_branch or '-'}).",
    )


def release_task(conn: Any, task_id: str) -> tuple[bool, str]:
    """Снимает бронь и возвращает задачу в `todo`."""
    with conn.cursor() as cur:
        cur.execute(
            """
            UPDATE agent_tasks
            SET status = 'todo',
                claimed_by = NULL,
                branch = NULL,
                claimed_at = NULL,
                done_at = NULL,
                updated_at = NOW()
            WHERE id = %s
            RETURNING id
            """,
            (task_id,),
        )
        row = cur.fetchone()
    if row is None:
        conn.rollback()
        return False, f"[ERROR] Задача '{task_id}' не найдена."
    conn.commit()
    return True, f"[RELEASED] {task_id} возвращена в status=todo."


def set_task_status(
    conn: Any,
    task_id: str,
    status: str,
    notes: str | None = None,
) -> tuple[bool, str]:
    """Переводит задачу в `review` или `done`."""
    if status == "done":
        sql = """
            UPDATE agent_tasks
            SET status = 'done',
                notes = COALESCE(%s, notes),
                done_at = NOW(),
                updated_at = NOW()
            WHERE id = %s
            RETURNING id
        """
    else:
        sql = """
            UPDATE agent_tasks
            SET status = %s,
                notes = COALESCE(%s, notes),
                updated_at = NOW()
            WHERE id = %s
            RETURNING id
        """
    params = (notes, task_id) if status == "done" else (status, notes, task_id)
    with conn.cursor() as cur:
        cur.execute(sql, params)
        row = cur.fetchone()
    if row is None:
        conn.rollback()
        return False, f"[ERROR] Задача '{task_id}' не найдена."
    conn.commit()
    return True, f"[UPDATED] {task_id} -> status={status}."


def format_tasks_table(tasks: Sequence[TaskRecord]) -> str:
    """Форматирует список задач в читаемую Markdown-таблицу."""
    if not tasks:
        return "Задачи не найдены."
    lines = [
        "| ID | Фаза | Роль | Статус | Кем занята | Ветка | Задача |",
        "| :--- | :--- | :--- | :--- | :--- | :--- | :--- |",
    ]
    for task in tasks:
        lines.append(
            f"| `{task.id}` | {task.phase} | {task.owner_role} | `{task.status}` | "
            f"{task.claimed_by or '—'} | `{task.branch}` | {task.title} |"
            if task.branch
            else f"| `{task.id}` | {task.phase} | {task.owner_role} | `{task.status}` | "
            f"{task.claimed_by or '—'} | — | {task.title} |"
        )
    return "\n".join(lines)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Координация задач между агентами PokeGrader AI через Supabase.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_init = sub.add_parser("init", help="Создать таблицу agent_tasks и засеять стартовые задачи.")
    p_init.add_argument(
        "--no-seed",
        action="store_true",
        help="Только создать таблицу без стартовых задач.",
    )

    p_list = sub.add_parser("list", help="Показать задачи.")
    p_list.add_argument("--status", choices=VALID_STATUSES, default=None)
    p_list.add_argument("--role", choices=VALID_ROLES, default=None)

    p_add = sub.add_parser("add", help="Добавить новую задачу.")
    p_add.add_argument("id", help="Уникальный slug задачи, например phase1-blur-filter.")
    p_add.add_argument("--title", required=True, help="Краткое описание задачи.")
    p_add.add_argument("--role", choices=VALID_ROLES, required=True, help="Кто выполняет.")
    p_add.add_argument("--phase", default="Фаза 1", help="Фаза из ROADMAP.md.")
    p_add.add_argument("--status", choices=VALID_STATUSES, default="todo")

    p_claim = sub.add_parser("claim", help="Атомарно забронировать задачу (todo -> in_progress).")
    p_claim.add_argument("id", help="ID задачи.")
    p_claim.add_argument("--by", required=True, help="Кто берет: lead, worker, lead_chat2 и т.д.")
    p_claim.add_argument("--branch", required=True, help="Имя Git-ветки для задачи.")

    p_release = sub.add_parser("release", help="Освободить задачу обратно в todo.")
    p_release.add_argument("id", help="ID задачи.")

    p_review = sub.add_parser("review", help="Отметить задачу как готовую к ревью (PR открыт).")
    p_review.add_argument("id", help="ID задачи.")
    p_review.add_argument("--notes", default=None, help="Ссылка на PR или комментарий.")

    p_done = sub.add_parser("done", help="Закрыть задачу (PR смержен в main).")
    p_done.add_argument("id", help="ID задачи.")
    p_done.add_argument("--notes", default=None, help="PR или итог.")

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Точка входа CLI."""
    load_dotenv()
    args = _build_parser().parse_args(argv)

    with get_db_connection() as conn:
        if args.command == "init":
            ensure_table(conn)
            count = 0 if args.no_seed else seed_tasks(conn)
            print(f"[OK] Таблица agent_tasks готова (добавлено задач: {count}).")
            return 0

        if args.command == "list":
            tasks = list_tasks(conn, status=args.status, owner_role=args.role)
            print(format_tasks_table(tasks))
            return 0

        if args.command == "add":
            add_task(
                conn,
                task_id=args.id,
                title=args.title,
                owner_role=args.role,
                phase=args.phase,
                status=args.status,
            )
            print(f"[ADDED] {args.id} ({args.role}, {args.phase})")
            return 0

        if args.command == "claim":
            ok, msg = claim_task(conn, task_id=args.id, claimed_by=args.by, branch=args.branch)
            print(msg)
            return 0 if ok else 1

        if args.command == "release":
            ok, msg = release_task(conn, task_id=args.id)
            print(msg)
            return 0 if ok else 1

        if args.command == "review":
            ok, msg = set_task_status(conn, task_id=args.id, status="review", notes=args.notes)
            print(msg)
            return 0 if ok else 1

        if args.command == "done":
            ok, msg = set_task_status(conn, task_id=args.id, status="done", notes=args.notes)
            print(msg)
            return 0 if ok else 1

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
