"""
Pytest configuration and isolated fixtures for PixelForge backend tests.

Guarantees complete test database isolation using an ephemeral SQLite file
in a temporary directory, ensuring backend/pixelforge.db is never touched.
"""

import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

# Ensure backend root is on sys.path
backend_dir = Path(__file__).resolve().parent.parent
if str(backend_dir) not in sys.path:
    sys.path.insert(0, str(backend_dir))

import app.api.routes as api_routes
import app.database.engine as db_engine
import app.database.init_db as db_init
from app.database.engine import Base, get_db
from app.main import app


@pytest.fixture(scope="session")
def test_db_path(tmp_path_factory):
    """Create an isolated temporary SQLite database file for the test session."""
    temp_dir = tmp_path_factory.mktemp("pixelforge_test_db")
    db_file = temp_dir / "test_pixelforge.db"
    return db_file


@pytest.fixture(scope="session")
def test_engine(test_db_path):
    """Create a SQLAlchemy engine connected strictly to the test database."""
    engine = create_engine(
        f"sqlite:///{test_db_path}",
        connect_args={"check_same_thread": False},
        echo=False,
    )
    # Create all tables on the isolated test engine
    Base.metadata.create_all(bind=engine)
    yield engine
    Base.metadata.drop_all(bind=engine)
    engine.dispose()


@pytest.fixture(scope="session")
def TestingSessionLocal(test_engine):
    """Create a sessionmaker bound to the test engine."""
    return sessionmaker(autocommit=False, autoflush=False, bind=test_engine)


@pytest.fixture(scope="session", autouse=True)
def override_db_bindings(test_engine, TestingSessionLocal):
    """
    Override global application engine and sessionmaker to point strictly
    to the isolated test database so production pixelforge.db is never touched.
    """
    orig_engine = db_engine.engine
    orig_sessionlocal = db_engine.SessionLocal
    orig_routes_sessionlocal = api_routes.SessionLocal
    orig_init_engine = db_init.engine

    # Apply overrides
    db_engine.engine = test_engine
    db_engine.SessionLocal = TestingSessionLocal
    api_routes.SessionLocal = TestingSessionLocal
    db_init.engine = test_engine

    def override_get_db():
        db = TestingSessionLocal()
        try:
            yield db
        finally:
            db.close()

    app.dependency_overrides[get_db] = override_get_db

    yield

    # Restore originals
    db_engine.engine = orig_engine
    db_engine.SessionLocal = orig_sessionlocal
    api_routes.SessionLocal = orig_routes_sessionlocal
    db_init.engine = orig_init_engine
    app.dependency_overrides.pop(get_db, None)


@pytest.fixture(scope="function")
def db_session(test_engine, TestingSessionLocal):
    """Provide a transactional database session for each test function, rolling back changes."""
    connection = test_engine.connect()
    transaction = connection.begin()
    session = TestingSessionLocal(bind=connection)

    yield session

    session.close()
    if transaction.is_active:
        transaction.rollback()
    connection.close()


@pytest.fixture(scope="function")
def client(override_db_bindings):
    """FastAPI TestClient wired to the isolated test environment."""
    with TestClient(app) as test_client:
        yield test_client

