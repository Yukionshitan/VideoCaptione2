# app/core/storage/database.py
import os
import logging
import threading
import weakref
from contextlib import contextmanager
from pathlib import Path

from sqlalchemy import create_engine, event
from sqlalchemy.orm import sessionmaker

from app.config import CACHE_PATH
from .models import Base
from .constants import CACHE_CONFIG

logger = logging.getLogger(__name__)


class _DatabasePool:
    """One engine and session factory per canonical SQLite file."""

    def __init__(self, db_path):
        self.db_path = db_path
        self.db_url = f"sqlite:///{db_path}"
        try:
            os.makedirs(os.path.dirname(self.db_path), exist_ok=True)
            self._engine = create_engine(
                self.db_url,
                connect_args={"check_same_thread": False, "timeout": 15},
                pool_pre_ping=True,
                pool_size=5,
                max_overflow=10,
                pool_recycle=3600,
            )

            @event.listens_for(self._engine, "connect")
            def _configure_sqlite(dbapi_connection, _connection_record):
                cursor = dbapi_connection.cursor()
                try:
                    cursor.execute("PRAGMA journal_mode=WAL")
                    cursor.execute("PRAGMA busy_timeout=15000")
                except Exception:
                    pass
                finally:
                    cursor.close()

            Base.metadata.create_all(self._engine)
            self._session_maker = sessionmaker(bind=self._engine)
            # Finalizers also run at interpreter exit, including for the pinned app pool.
            weakref.finalize(self, self._engine.dispose)
        except Exception as e:
            if hasattr(self, "_engine"):
                self._engine.dispose()
            logger.error(f"Failed to initialize database: {str(e)}")
            raise


class DatabaseManager:
    """Lightweight handle. Closing a client never disposes a peer's live pool."""

    _lock = threading.RLock()
    _pools = weakref.WeakValueDictionary()
    _app_pool = None

    def __init__(self, app_data_path: str):
        self.db_path = str((Path(app_data_path) / CACHE_CONFIG["db_filename"]).resolve())
        self.db_url = f"sqlite:///{self.db_path}"
        self._pool = None
        self.init_db()

    def init_db(self):
        key = os.path.normcase(self.db_path)
        with self._lock:
            pool = self._pools.get(key)
            if pool is None:
                pool = _DatabasePool(self.db_path)
                self._pools[key] = pool
                # Keep the production pool warm between tasks. Temporary databases
                # are released with their last handle (important on Windows).
                if Path(self.db_path).parent == Path(CACHE_PATH).resolve():
                    DatabaseManager._app_pool = pool
            self._pool = pool
            return pool

    @property
    def _engine(self):
        return self._pool._engine if self._pool is not None else None

    def close(self):
        with self._lock:
            self._pool = None

    def checkpoint(self):
        pool = self._pool or self.init_db()
        with pool._engine.connect() as conn:
            # Do not wait behind an active reader during startup maintenance.
            conn.exec_driver_sql("PRAGMA busy_timeout=0")
            try:
                return conn.exec_driver_sql("PRAGMA wal_checkpoint(TRUNCATE)").one()
            finally:
                conn.exec_driver_sql("PRAGMA busy_timeout=15000")

    @contextmanager
    def get_session(self):
        pool = self._pool or self.init_db()
        session = pool._session_maker()
        try:
            yield session
            session.commit()
        except Exception as e:
            session.rollback()
            logger.error(f"Database session error: {str(e)}")
            raise
        finally:
            session.close()
