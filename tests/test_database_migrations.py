"""Smoke tests for fresh and legacy Alembic database upgrades."""
import pytest
from sqlalchemy import create_engine, inspect, text


@pytest.mark.parametrize("legacy", [False, True])
def test_upgrade_database_reaches_head(tmp_path, monkeypatch, legacy):
    from backend.app import database

    db_path = tmp_path / ("legacy.db" if legacy else "fresh.db")
    url = f"sqlite:///{db_path.as_posix()}"
    test_engine = create_engine(url, connect_args={"check_same_thread": False})
    original_engine, original_url = database.engine, database.DATABASE_URL
    monkeypatch.setattr(database, "engine", test_engine)
    monkeypatch.setattr(database, "DATABASE_URL", url)
    try:
        if legacy:
            # This is the shape produced by the old create_tables startup path.
            database.create_tables()
        database.upgrade_database()
        inspector = inspect(test_engine)
        assert "val_total_loss" in {
            column["name"] for column in inspector.get_columns("training_runs")
        }
        assert {"edge_processing_ms", "total_pipeline_ms", "timing_schema_version"} <= {
            column["name"] for column in inspector.get_columns("network_logs")
        }
        with test_engine.connect() as connection:
            assert connection.execute(text("SELECT version_num FROM alembic_version")).scalar_one() == "0003"
    finally:
        test_engine.dispose()
        monkeypatch.setattr(database, "engine", original_engine)
        monkeypatch.setattr(database, "DATABASE_URL", original_url)
