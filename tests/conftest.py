import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pytest

from auction_predictor.db import init_db, session_scope
from auction_predictor.db.session import get_engine


@pytest.fixture()
def session(tmp_path):
    """테스트마다 격리된 임시 SQLite DB."""
    db_url = f"sqlite:///{tmp_path / 'test.db'}"
    init_db(db_url)
    with session_scope(db_url) as s:
        yield s
    # 다음 테스트가 새 URL을 쓰도록 엔진 캐시는 get_engine이 URL 비교로 갱신
    get_engine(db_url)
