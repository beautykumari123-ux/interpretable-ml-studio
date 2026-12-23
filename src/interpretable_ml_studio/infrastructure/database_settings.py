"""MySQL connection settings loaded from environment variables."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv


@dataclass(frozen=True)
class MySQLSettings:
    host: str
    port: int
    user: str
    password: str
    database: str

    def connection_kwargs(self) -> dict[str, object]:
        return {
            "host": self.host,
            "port": self.port,
            "user": self.user,
            "password": self.password,
            "database": self.database,
        }


def load_mysql_settings(project_root: Path | None = None) -> MySQLSettings | None:
    root = project_root or _default_project_root()
    load_dotenv(root / ".env")
    database = os.getenv("MYSQL_DATABASE")
    if not database:
        return None
    return MySQLSettings(
        host=os.getenv("MYSQL_HOST", "localhost"),
        port=int(os.getenv("MYSQL_PORT", "3306")),
        user=os.getenv("MYSQL_USER", "root"),
        password=os.getenv("MYSQL_PASSWORD", ""),
        database=database,
    )


def _default_project_root() -> Path:
    return Path(__file__).resolve().parents[3]