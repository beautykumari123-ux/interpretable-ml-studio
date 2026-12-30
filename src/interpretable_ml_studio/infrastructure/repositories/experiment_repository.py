"""Experiment persistence: in-memory (tests) and MySQL (runtime)."""

from __future__ import annotations

from typing import Protocol

import mysql.connector
from mysql.connector import MySQLConnection

from interpretable_ml_studio.application.experiment_record import ExperimentRecord
from interpretable_ml_studio.infrastructure.database_settings import (
    MySQLSettings,
    load_mysql_settings,
)
from interpretable_ml_studio.infrastructure.mysql_schema import SCHEMA_STATEMENTS


class ExperimentRepository(Protocol):
    def ensure_schema(self) -> None: ...

    def save(self, record: ExperimentRecord) -> int: ...

    def save_many(self, records: list[ExperimentRecord]) -> list[int]: ...


class InMemoryExperimentRepository:
    """Test double without a database server."""

    def __init__(self) -> None:
        self._records: list[ExperimentRecord] = []
        self._next_id = 1

    def ensure_schema(self) -> None:
        return None

    def save(self, record: ExperimentRecord) -> int:
        experiment_id = self._next_id
        self._next_id += 1
        self._records.append(record)
        return experiment_id

    def save_many(self, records: list[ExperimentRecord]) -> list[int]:
        return [self.save(record) for record in records]

    @property
    def records(self) -> list[ExperimentRecord]:
        return list(self._records)


class MySqlExperimentRepository:
    def __init__(self, settings: MySQLSettings) -> None:
        self._settings = settings

    def ensure_schema(self) -> None:
        connection = self._connect()
        try:
            cursor = connection.cursor()
            for statement in SCHEMA_STATEMENTS:
                cursor.execute(statement)
            connection.commit()
        finally:
            connection.close()

    def save(self, record: ExperimentRecord) -> int:
        return self.save_many([record])[0]

    def save_many(self, records: list[ExperimentRecord]) -> list[int]:
        """Persist all records in one transaction (all succeed or none)."""
        if not records:
            return []
        connection = self._connect()
        try:
            saved_ids: list[int] = []
            for record in records:
                experiment_id = self._insert_experiment(connection, record)
                self._insert_hyperparameters(
                    connection, experiment_id, record.hyperparameters
                )
                self._insert_metrics(connection, experiment_id, record.metrics)
                self._insert_feature_insights(
                    connection, experiment_id, record.feature_insights
                )
                saved_ids.append(experiment_id)
            connection.commit()
            return saved_ids
        except Exception:
            connection.rollback()
            raise
        finally:
            connection.close()

    def _connect(self) -> MySQLConnection:
        return mysql.connector.connect(**self._settings.connection_kwargs())

    def _insert_experiment(
        self,
        connection: MySQLConnection,
        record: ExperimentRecord,
    ) -> int:
        cursor = connection.cursor()
        cursor.execute(
            """
            INSERT INTO experiments (
                problem_id, algorithm, evaluation_type,
                n_splits, train_size, test_size
            ) VALUES (%s, %s, %s, %s, %s, %s)
            """,
            (
                record.problem_id,
                record.algorithm,
                record.evaluation_type,
                record.n_splits,
                record.train_size,
                record.test_size,
            ),
        )
        return int(cursor.lastrowid)

    def _insert_hyperparameters(
        self,
        connection: MySQLConnection,
        experiment_id: int,
        hyperparameters: dict[str, str],
    ) -> None:
        if not hyperparameters:
            return
        cursor = connection.cursor()
        rows = [(experiment_id, name, value) for name, value in hyperparameters.items()]
        cursor.executemany(
            """
            INSERT INTO hyperparameters (experiment_id, name, value)
            VALUES (%s, %s, %s)
            """,
            rows,
        )

    def _insert_metrics(
        self,
        connection: MySQLConnection,
        experiment_id: int,
        metrics: dict[str, float],
    ) -> None:
        cursor = connection.cursor()
        rows = [(experiment_id, name, value) for name, value in metrics.items()]
        cursor.executemany(
            """
            INSERT INTO metrics (experiment_id, name, value)
            VALUES (%s, %s, %s)
            """,
            rows,
        )

    def _insert_feature_insights(
        self,
        connection: MySQLConnection,
        experiment_id: int,
        feature_insights: list[tuple[str, float]],
    ) -> None:
        if not feature_insights:
            return
        cursor = connection.cursor()
        rows = [(experiment_id, name, score) for name, score in feature_insights]
        cursor.executemany(
            """
            INSERT INTO feature_insights (experiment_id, feature_name, importance)
            VALUES (%s, %s, %s)
            """,
            rows,
        )


def create_experiment_repository() -> ExperimentRepository | None:
    settings = load_mysql_settings()
    if settings is None:
        return None
    return MySqlExperimentRepository(settings)
