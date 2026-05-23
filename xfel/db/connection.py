"""
Database connection layer.

Supports MySQL/MariaDB (production) and SQLite (local testing).
MySQL is used in production as a drop-in for the NERSC Spin MySQL service
described in Section 2.4 and deployed via spin/mysql-p175/docker-compose.yml.

Environment variables (MySQL mode):
    XFEL_DB_HOST     — default: 127.0.0.1
    XFEL_DB_PORT     — default: 55006  (matches docker-compose.yml external port)
    XFEL_DB_NAME     — default: mydb
    XFEL_DB_USER     — default: p175-user
    XFEL_DB_PASSWORD — required for MySQL
"""

from __future__ import annotations

import os
import sqlite3
import threading
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

_SQLITE_SENTINEL = ":memory:"


class DBConnection:
    """
    Thin connection wrapper that presents a unified cursor API regardless of
    whether the backend is MySQL or SQLite.

    MySQL mirrors the production NERSC Spin deployment (spin/mysql-p175).
    SQLite is used for unit tests and local development without Docker.
    """

    def __init__(
        self,
        backend: str = "sqlite",
        db_path: str = _SQLITE_SENTINEL,
        host: str | None = None,
        port: int | None = None,
        database: str | None = None,
        user: str | None = None,
        password: str | None = None,
    ):
        self.backend = backend.lower()
        if self.backend not in ("sqlite", "mysql"):
            raise ValueError(f"backend must be 'sqlite' or 'mysql', got {backend!r}")

        if self.backend == "sqlite":
            self._in_memory = db_path == _SQLITE_SENTINEL
            self._db_path = db_path
            self._lock = threading.Lock()
            self._conn: sqlite3.Connection | None = None
            self._init_sqlite()
        else:
            self._mysql_cfg = {
                "host": host or os.environ.get("XFEL_DB_HOST", "127.0.0.1"),
                "port": int(port or os.environ.get("XFEL_DB_PORT", "55006")),
                "database": database or os.environ.get("XFEL_DB_NAME", "mydb"),
                "user": user or os.environ.get("XFEL_DB_USER", "p175-user"),
                "password": password or os.environ.get("XFEL_DB_PASSWORD", ""),
                "autocommit": False,
            }

    # ------------------------------------------------------------------
    # SQLite helpers
    # ------------------------------------------------------------------

    def _init_sqlite(self):
        import sqlite3 as _sqlite3
        if self._in_memory:
            self._conn = _sqlite3.connect(":memory:", check_same_thread=False)
            self._conn.row_factory = _sqlite3.Row
            self._apply_sqlite_schema()
        # File-backed connections are created per-context

    def _apply_sqlite_schema(self):
        """Apply an SQLite-compatible version of the cctbx.xfel schema."""
        schema_path = Path(__file__).parent / "schema_sqlite.sql"
        ddl = schema_path.read_text()
        with self._lock:
            self._conn.executescript(ddl)

    def cursor(self):
        if self.backend == "sqlite":
            return self._sqlite_cursor()
        else:
            return self._mysql_cursor()

    @contextmanager
    def _sqlite_cursor(self):
        import sqlite3 as _sqlite3
        if self._in_memory:
            with self._lock:
                cur = self._conn.cursor()
                try:
                    yield cur
                    self._conn.commit()
                except Exception:
                    self._conn.rollback()
                    raise
        else:
            conn = _sqlite3.connect(self._db_path, timeout=30, check_same_thread=False)
            conn.row_factory = _sqlite3.Row
            try:
                cur = conn.cursor()
                yield cur
                conn.commit()
            except Exception:
                conn.rollback()
                raise
            finally:
                conn.close()

    @contextmanager
    def _mysql_cursor(self):
        try:
            import mysql.connector as mc
        except ImportError as e:
            raise ImportError(
                "mysql-connector-python is required for MySQL backend. "
                "Install with: pip install mysql-connector-python"
            ) from e

        conn = mc.connect(**self._mysql_cfg)
        try:
            cur = conn.cursor(dictionary=True)
            yield cur
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            cur.close()
            conn.close()

    def execute(self, sql: str, params: tuple = ()) -> list[dict]:
        """Execute a single statement and return all rows as dicts."""
        with self.cursor() as cur:
            cur.execute(sql, params)
            try:
                rows = cur.fetchall()
                if rows and not isinstance(rows[0], dict):
                    # SQLite Row → dict
                    return [dict(r) for r in rows]
                return rows or []
            except Exception:
                return []

    def executemany(self, sql: str, params_seq: list[tuple]):
        """Batch-execute a statement (mirrors LAST_INSERT_ID optimisation §3.3)."""
        with self.cursor() as cur:
            cur.executemany(sql, params_seq)

    def lastrowid(self, sql: str, params: tuple = ()) -> int:
        """Execute INSERT and return the auto-increment id."""
        with self.cursor() as cur:
            cur.execute(sql, params)
            return cur.lastrowid
