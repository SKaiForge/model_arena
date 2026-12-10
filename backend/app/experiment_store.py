from __future__ import annotations

import json
import os
import sqlite3
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Generator, Literal

ExperimentStatus = Literal["queued", "running", "completed", "failed"]


@dataclass(frozen=True)
class ExperimentRecord:
    id: str
    status: ExperimentStatus
    prompt: str
    model_ids: list[str]
    results: list[dict[str, object]] | None
    error: str | None
    created_at: str


class ExperimentStore:
    def __init__(self, database_path: str | Path | None = None) -> None:
        configured_path = database_path or os.getenv("EXPERIMENTS_DB_PATH")
        self.database_path = (
            Path(configured_path)
            if configured_path
            else Path(__file__).resolve().parents[1] / "experiments.sqlite3"
        )
        self.database_path.parent.mkdir(parents=True, exist_ok=True)
        with self._connection() as connection:
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS experiments (
                    id TEXT PRIMARY KEY,
                    status TEXT NOT NULL,
                    prompt TEXT NOT NULL,
                    model_ids_json TEXT NOT NULL,
                    results_json TEXT,
                    error TEXT,
                    created_at TEXT NOT NULL
                )
                """
            )

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.database_path, timeout=10.0)
        connection.row_factory = sqlite3.Row
        return connection

    @contextmanager
    def _connection(self) -> Generator[sqlite3.Connection, None, None]:
        connection = self._connect()
        try:
            with connection:
                yield connection
        finally:
            connection.close()

    def create(
        self,
        experiment_id: str,
        prompt: str,
        model_ids: list[str],
    ) -> str:
        created_at = datetime.now(timezone.utc).isoformat()
        with self._connection() as connection:
            connection.execute(
                """
                INSERT INTO experiments
                    (id, status, prompt, model_ids_json, created_at)
                VALUES (?, 'queued', ?, ?, ?)
                """,
                (experiment_id, prompt, json.dumps(model_ids), created_at),
            )
        return created_at

    def mark_running(self, experiment_id: str) -> None:
        self._update(
            experiment_id,
            "UPDATE experiments SET status = 'running' WHERE id = ?",
            (experiment_id,),
        )

    def mark_completed(
        self,
        experiment_id: str,
        results: list[dict[str, object]],
    ) -> None:
        self._update(
            experiment_id,
            """
            UPDATE experiments
            SET status = 'completed', results_json = ?, error = NULL
            WHERE id = ?
            """,
            (json.dumps(results), experiment_id),
        )

    def mark_failed(self, experiment_id: str, error: str) -> None:
        self._update(
            experiment_id,
            """
            UPDATE experiments
            SET status = 'failed', error = ?
            WHERE id = ?
            """,
            (error, experiment_id),
        )

    def get(self, experiment_id: str) -> ExperimentRecord | None:
        with self._connection() as connection:
            row = connection.execute(
                """
                SELECT id, status, prompt, model_ids_json, results_json, error, created_at
                FROM experiments
                WHERE id = ?
                """,
                (experiment_id,),
            ).fetchone()

        if row is None:
            return None

        results_json = row["results_json"]
        results = json.loads(results_json) if results_json is not None else None
        return self._record(row, results)

    def list(self) -> list[ExperimentRecord]:
        with self._connection() as connection:
            rows = connection.execute(
                """
                SELECT id, status, prompt, model_ids_json, error, created_at
                FROM experiments ORDER BY created_at DESC, id DESC
                """
            ).fetchall()
        return [self._record(row, None) for row in rows]

    @staticmethod
    def _record(
        row: sqlite3.Row, results: list[dict[str, object]] | None
    ) -> ExperimentRecord:
        return ExperimentRecord(
            id=row["id"],
            status=row["status"],
            prompt=row["prompt"],
            model_ids=json.loads(row["model_ids_json"]),
            results=results,
            error=row["error"],
            created_at=row["created_at"],
        )

    def _update(
        self,
        experiment_id: str,
        statement: str,
        parameters: tuple[object, ...],
    ) -> None:
        with self._connection() as connection:
            cursor = connection.execute(statement, parameters)
            if cursor.rowcount == 0:
                raise KeyError(f"Experiment {experiment_id!r} does not exist")
