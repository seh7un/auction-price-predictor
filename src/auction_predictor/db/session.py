"""엔진/세션 팩토리 및 스키마 생성."""
from __future__ import annotations

from contextlib import contextmanager
from typing import Iterator

from sqlalchemy import create_engine
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session, sessionmaker

from ..config import settings
from .models import Base

_engine: Engine | None = None
_SessionLocal: sessionmaker[Session] | None = None


def get_engine(db_url: str | None = None) -> Engine:
    global _engine, _SessionLocal
    url = db_url or settings.db_url
    if _engine is None or str(_engine.url) != url:
        # SQLite + 멀티스레드(Streamlit)에서 안전하게
        connect_args = {"check_same_thread": False} if url.startswith("sqlite") else {}
        _engine = create_engine(url, future=True, connect_args=connect_args)
        _SessionLocal = sessionmaker(bind=_engine, expire_on_commit=False, future=True)
    return _engine


def init_db(db_url: str | None = None) -> Engine:
    """스키마 생성 (마이그레이션 진입점). 존재하면 무시."""
    engine = get_engine(db_url)
    Base.metadata.create_all(engine)
    return engine


@contextmanager
def session_scope(db_url: str | None = None) -> Iterator[Session]:
    get_engine(db_url)
    assert _SessionLocal is not None
    session = _SessionLocal()
    try:
        yield session
        session.commit()
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()
