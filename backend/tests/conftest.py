from collections.abc import Generator
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, event
from sqlalchemy.orm import Session, sessionmaker
from sqlalchemy.pool import StaticPool

from backend.app.api import runs as runs_api
from backend.app.core.config import get_settings
from backend.app.core.db import get_db
from backend.app.main import app
from backend.app.models import Base


@pytest.fixture
def database_and_storage(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> Generator[tuple[sessionmaker[Session], Path], None, None]:
    engine = create_engine(
        "sqlite+pysqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )

    @event.listens_for(engine, "connect")
    def enable_foreign_keys(connection, record) -> None:
        del record
        cursor = connection.cursor()
        cursor.execute("PRAGMA foreign_keys=ON")
        cursor.close()

    Base.metadata.create_all(engine)
    session_factory = sessionmaker(bind=engine, expire_on_commit=False)
    storage_dir = tmp_path / "storage"
    monkeypatch.setattr(get_settings(), "storage_dir", storage_dir)
    try:
        yield session_factory, storage_dir
    finally:
        engine.dispose()


@pytest.fixture
def evaluation_client(database_and_storage, monkeypatch):
    factory, _ = database_and_storage

    def override_db():
        with factory() as session:
            yield session

    monkeypatch.setitem(app.dependency_overrides, get_db, override_db)
    monkeypatch.setattr(runs_api, "get_session_factory", lambda: factory)
    with TestClient(app) as client:
        yield client
