"""DB 스키마 생성 (마이그레이션 진입점).

    python scripts/init_db.py
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from auction_predictor.config import settings
from auction_predictor.db import init_db


def main() -> None:
    engine = init_db()
    print(f"[OK] 스키마 생성 완료: {engine.url}")
    print(f"     준공 컷오프 년도: {settings.built_year_cutoff()} 이상 (준공 {settings.max_building_age_years}년 이하)")


if __name__ == "__main__":
    main()
