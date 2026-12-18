from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from app.api import (
    backtest,
    decision,
    experiments,
    health,
    jobs,
    leader,
    portfolio,
    production,
    qlib_status,
    rdagent,
    settings,
    watchlist,
    workflows,
)
from app.core.config import settings as app_settings
from app.db.database import SessionLocal, create_tables
from app.services.settings_store import (
    DEFAULT_MLFLOW_TRACKING_URI,
    get_mlflow_tracking_uri,
    set_mlflow_tracking_uri,
)
from app.services.workflow_service import create_default_templates

_REPORT_DIR = Path(__file__).resolve().parents[2] / "storage" / "production" / "reports"


@asynccontextmanager
async def lifespan(app: FastAPI):
    create_tables()
    create_default_templates()
    # Seed default MLflow URI to qlib examples/mlruns on first boot.
    db = SessionLocal()
    try:
        current = get_mlflow_tracking_uri(db)
        if not current or current.endswith("/apps/studio/mlruns"):
            set_mlflow_tracking_uri(db, DEFAULT_MLFLOW_TRACKING_URI)
    finally:
        db.close()
    yield


app = FastAPI(
    title=app_settings.app_name,
    version=app_settings.app_version,
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=app_settings.cors_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(health.router, prefix="/api")
app.include_router(qlib_status.router, prefix="/api")
app.include_router(settings.router, prefix="/api")
app.include_router(workflows.router, prefix="/api")
app.include_router(jobs.router, prefix="/api")
app.include_router(experiments.router, prefix="/api")
app.include_router(backtest.router, prefix="/api")
app.include_router(decision.router, prefix="/api")
app.include_router(leader.router, prefix="/api")
app.include_router(portfolio.router, prefix="/api")
app.include_router(watchlist.router, prefix="/api")
app.include_router(production.router, prefix="/api")
app.include_router(rdagent.router, prefix="/api")

_REPORT_DIR.mkdir(parents=True, exist_ok=True)
app.mount(
    "/api/production/artifacts",
    StaticFiles(directory=str(_REPORT_DIR)),
    name="production_artifacts",
)
