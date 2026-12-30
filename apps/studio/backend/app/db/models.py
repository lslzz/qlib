from datetime import datetime
from typing import Optional

from sqlalchemy import Boolean, DateTime, Float, Integer, String, UniqueConstraint, func
from sqlalchemy.orm import Mapped, mapped_column

from app.db.database import Base


class Setting(Base):
    __tablename__ = "settings"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    key: Mapped[str] = mapped_column(String(255), unique=True, nullable=False, index=True)
    value: Mapped[str] = mapped_column(String, nullable=False)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime, server_default=func.now(), onupdate=func.now()
    )


class Job(Base):
    __tablename__ = "jobs"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    name: Mapped[str] = mapped_column(String(255), nullable=False)
    type: Mapped[str] = mapped_column(String(50), default="qrun")
    workflow_path: Mapped[str] = mapped_column(String(512), nullable=False)
    working_dir: Mapped[str] = mapped_column(String(512), default=".")
    scenario: Mapped[Optional[str]] = mapped_column(String(100), nullable=True)
    status: Mapped[str] = mapped_column(String(50), default="pending")
    pid: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    log_path: Mapped[Optional[str]] = mapped_column(String(512), nullable=True)
    exit_code: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    started_at: Mapped[Optional[datetime]] = mapped_column(DateTime, nullable=True)
    finished_at: Mapped[Optional[datetime]] = mapped_column(DateTime, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, server_default=func.now())


class PortfolioConfig(Base):
    """Persistent live/shadow portfolio configuration."""

    __tablename__ = "portfolio_configs"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    account_key: Mapped[str] = mapped_column(String(64), unique=True, nullable=False, default="default")
    preset: Mapped[str] = mapped_column(String(32), nullable=False, default="top10")
    topk: Mapped[int] = mapped_column(Integer, nullable=False, default=10)
    n_drop: Mapped[int] = mapped_column(Integer, nullable=False, default=3)
    max_per_l2: Mapped[int] = mapped_column(Integer, nullable=False, default=2)
    total_capital: Mapped[float] = mapped_column(Float, nullable=False, default=300000.0)
    cash_balance: Mapped[float] = mapped_column(Float, nullable=False, default=300000.0)
    use_market_regime: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True)
    use_inverse_vol: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True)
    rebalance_weekday: Mapped[int] = mapped_column(Integer, nullable=False, default=4)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime, server_default=func.now(), onupdate=func.now()
    )


class PortfolioPosition(Base):
    """Current live/shadow holdings ledger."""

    __tablename__ = "portfolio_positions"
    __table_args__ = (
        UniqueConstraint("account_key", "instrument", name="uq_portfolio_account_inst"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    account_key: Mapped[str] = mapped_column(String(64), nullable=False, default="default", index=True)
    instrument: Mapped[str] = mapped_column(String(16), nullable=False, index=True)
    name: Mapped[str] = mapped_column(String(64), nullable=False, default="")
    shares: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    avg_cost: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    entry_date: Mapped[str] = mapped_column(String(16), nullable=False, default="")
    last_rebalance_date: Mapped[str] = mapped_column(String(16), nullable=False, default="")
    l1_industry: Mapped[str] = mapped_column(String(64), nullable=False, default="其他")
    l2_industry: Mapped[str] = mapped_column(String(64), nullable=False, default="其他")
    notes: Mapped[str] = mapped_column(String(255), nullable=False, default="")
    updated_at: Mapped[datetime] = mapped_column(
        DateTime, server_default=func.now(), onupdate=func.now()
    )


class PortfolioTrade(Base):
    """Executed rebalance / manual trade ledger."""

    __tablename__ = "portfolio_trades"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    account_key: Mapped[str] = mapped_column(String(64), nullable=False, default="default", index=True)
    trade_date: Mapped[str] = mapped_column(String(16), nullable=False, index=True)
    instrument: Mapped[str] = mapped_column(String(16), nullable=False, index=True)
    name: Mapped[str] = mapped_column(String(64), nullable=False, default="")
    side: Mapped[str] = mapped_column(String(8), nullable=False)  # BUY | SELL
    shares: Mapped[int] = mapped_column(Integer, nullable=False)
    price: Mapped[float] = mapped_column(Float, nullable=False)
    amount: Mapped[float] = mapped_column(Float, nullable=False)
    commission: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    reason: Mapped[str] = mapped_column(String(128), nullable=False, default="")
    signal_asof: Mapped[str] = mapped_column(String(16), nullable=False, default="")
    created_at: Mapped[datetime] = mapped_column(DateTime, server_default=func.now())
    source: Mapped[Optional[str]] = mapped_column(String(16), nullable=True)  # manual | simulated; NULL = legacy
    price_source: Mapped[Optional[str]] = mapped_column(String(32), nullable=True)
    price_time: Mapped[Optional[str]] = mapped_column(String(32), nullable=True)
    filled_at: Mapped[Optional[str]] = mapped_column(String(32), nullable=True)
    fee_source: Mapped[Optional[str]] = mapped_column(String(16), nullable=True)
    dedupe_key: Mapped[Optional[str]] = mapped_column(String(128), nullable=True, index=True)
    request_hash: Mapped[Optional[str]] = mapped_column(String(64), nullable=True)
    release_id: Mapped[Optional[str]] = mapped_column(String(128), nullable=True)


class PortfolioNavSnapshot(Base):
    """Daily/rebalance account equity snapshots for live vs shadow tracking."""

    __tablename__ = "portfolio_nav_snapshots"
    __table_args__ = (
        UniqueConstraint("account_key", "snap_date", name="uq_nav_account_date"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    account_key: Mapped[str] = mapped_column(String(64), nullable=False, default="default", index=True)
    snap_date: Mapped[str] = mapped_column(String(16), nullable=False, index=True)
    total_equity: Mapped[float] = mapped_column(Float, nullable=False)
    cash_balance: Mapped[float] = mapped_column(Float, nullable=False)
    market_value: Mapped[float] = mapped_column(Float, nullable=False)
    position_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    benchmark_close: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    shadow_nav: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, server_default=func.now())


class PortfolioLedgerEvent(Base):
    """Append-only journal of every change to an account's cash or holdings."""

    __tablename__ = "portfolio_ledger_events"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    account_key: Mapped[str] = mapped_column(String(64), nullable=False, default="default", index=True)
    day: Mapped[str] = mapped_column(String(16), nullable=False, index=True)
    recorded_at: Mapped[str] = mapped_column(String(32), nullable=False)
    kind: Mapped[str] = mapped_column(String(32), nullable=False)
    cash_delta: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    cash_after: Mapped[float] = mapped_column(Float, nullable=False)
    positions_after: Mapped[str] = mapped_column(String, nullable=False, default="{}")
    detail: Mapped[str] = mapped_column(String, nullable=False, default="{}")


class PortfolioOrderRequest(Base):
    """One booked order batch per request key."""

    __tablename__ = "portfolio_order_requests"
    __table_args__ = (UniqueConstraint("account_key", "request_key", name="uq_order_request_key"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    account_key: Mapped[str] = mapped_column(String(64), nullable=False, default="default", index=True)
    request_key: Mapped[str] = mapped_column(String(128), nullable=False)
    request_hash: Mapped[str] = mapped_column(String(64), nullable=False)
    source: Mapped[str] = mapped_column(String(16), nullable=False)
    plan_id: Mapped[Optional[str]] = mapped_column(String(64), nullable=True)
    binding: Mapped[str] = mapped_column(String, nullable=False, default="{}")
    recorded_at: Mapped[str] = mapped_column(String(32), nullable=False)


class PortfolioNavRevision(Base):
    """Every distinct valuation of an account day, with its inputs."""

    __tablename__ = "portfolio_nav_revisions"
    __table_args__ = (UniqueConstraint("account_key", "snap_date", "revision", name="uq_nav_revision"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    account_key: Mapped[str] = mapped_column(String(64), nullable=False, default="default", index=True)
    snap_date: Mapped[str] = mapped_column(String(16), nullable=False, index=True)
    revision: Mapped[int] = mapped_column(Integer, nullable=False)
    digest: Mapped[str] = mapped_column(String(64), nullable=False)
    source: Mapped[str] = mapped_column(String(32), nullable=False)
    recorded_at: Mapped[str] = mapped_column(String(32), nullable=False)
    body: Mapped[str] = mapped_column(String, nullable=False)


class PortfolioDecisionEvent(Base):
    """Append-only record of desk decisions, booked outcomes and refused order batches."""

    __tablename__ = "portfolio_decision_events"
    __table_args__ = (UniqueConstraint("account_key", "event_key", name="uq_decision_event_key"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    account_key: Mapped[str] = mapped_column(String(64), nullable=False, default="default", index=True)
    event_key: Mapped[str] = mapped_column(String(160), nullable=False)
    day: Mapped[str] = mapped_column(String(16), nullable=False, index=True)
    kind: Mapped[str] = mapped_column(String(32), nullable=False)
    recorded_at: Mapped[str] = mapped_column(String(32), nullable=False)
    release_id: Mapped[Optional[str]] = mapped_column(String(128), nullable=True)
    plan_id: Mapped[Optional[str]] = mapped_column(String(64), nullable=True)
    body: Mapped[str] = mapped_column(String, nullable=False, default="{}")
