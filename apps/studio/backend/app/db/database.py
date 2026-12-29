from sqlalchemy import create_engine, inspect, text
from sqlalchemy.orm import DeclarativeBase, sessionmaker

from app.core.config import settings

engine = create_engine(
    settings.database_url,
    connect_args={"check_same_thread": False},
)

SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)


class Base(DeclarativeBase):
    pass


def _migrate_jobs_table() -> None:
    """Add missing columns to jobs table if they don't exist."""
    inspector = inspect(engine)
    columns = {col["name"] for col in inspector.get_columns("jobs")}

    migrations = []
    if "type" not in columns:
        migrations.append("ALTER TABLE jobs ADD COLUMN type TEXT DEFAULT 'qrun'")
    if "working_dir" not in columns:
        migrations.append("ALTER TABLE jobs ADD COLUMN working_dir TEXT DEFAULT '.'")
    if "scenario" not in columns:
        migrations.append("ALTER TABLE jobs ADD COLUMN scenario TEXT")

    if migrations:
        with engine.begin() as conn:
            for stmt in migrations:
                conn.execute(text(stmt))


_TRADE_COLUMNS = {
    "source": "VARCHAR(16)", "price_source": "VARCHAR(32)", "price_time": "VARCHAR(32)",
    "filled_at": "VARCHAR(32)", "fee_source": "VARCHAR(16)", "dedupe_key": "VARCHAR(128)",
    "request_hash": "VARCHAR(64)", "release_id": "VARCHAR(128)",
}


def migrate_trade_columns(bind=None) -> None:
    """Add provenance columns; existing rows keep NULL."""
    bind = bind or engine
    have = {c["name"] for c in inspect(bind).get_columns("portfolio_trades")}
    missing = [c for c in _TRADE_COLUMNS if c not in have]
    if missing:
        with bind.begin() as conn:
            for c in missing:
                conn.execute(text(f"ALTER TABLE portfolio_trades ADD COLUMN {c} {_TRADE_COLUMNS[c]}"))
            conn.execute(text("CREATE INDEX IF NOT EXISTS ix_portfolio_trades_dedupe_key "
                              "ON portfolio_trades (dedupe_key)"))


def create_tables() -> None:
    Base.metadata.create_all(bind=engine)
    migrate_trade_columns()
    if "jobs" in inspect(engine).get_table_names():
        _migrate_jobs_table()


def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
