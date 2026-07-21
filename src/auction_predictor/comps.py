"""실거래가 comparables 매칭.

매물과 같은 시군구(법정동코드) + 유사 면적대 + 최근 기간의 실거래를 골라
'면적당 단가(원/㎡)' 기준 통계를 만든다. 이 단가가 예측 모델의 핵심 피처.
"""
from __future__ import annotations

import statistics
from dataclasses import dataclass

from sqlalchemy import select
from sqlalchemy.orm import Session

from .config import settings
from .db.models import RealTransaction


def area_bucket(area_m2: float | None) -> str:
    """면적대 그룹핑(㎡). calibration 그룹/comps 필터 공용."""
    if area_m2 is None:
        return "unknown"
    if area_m2 < 33:
        return "~33"
    if area_m2 < 45:
        return "33-45"
    if area_m2 < 60:
        return "45-60"
    return "60+"


@dataclass
class CompStats:
    n: int
    unit_price_mean: float | None  # 원/㎡
    unit_price_median: float | None
    used_fallback: bool  # 면적/기간 조건을 완화했는지


def _unit_prices(rows: list[RealTransaction]) -> list[float]:
    return [r.deal_amount / r.exclusive_area for r in rows if r.exclusive_area]


def get_comp_stats(
    session: Session,
    lawd_cd: str | None,
    exclusive_area: float | None,
    recent_yms: list[str] | None = None,
    area_tol_pct: float | None = None,
) -> CompStats:
    """매물에 매칭되는 실거래 통계 반환. 표본이 없으면 조건을 완화(fallback)."""
    if not lawd_cd:
        return CompStats(0, None, None, used_fallback=False)

    tol = (area_tol_pct if area_tol_pct is not None else settings.comps_area_tolerance_pct) / 100.0
    stmt = select(RealTransaction).where(RealTransaction.lawd_cd == lawd_cd)
    if recent_yms:
        stmt = stmt.where(RealTransaction.deal_ym.in_(recent_yms))
    rows = list(session.scalars(stmt))

    # 1차: 면적대 유사 필터
    used_fallback = False
    if exclusive_area:
        lo, hi = exclusive_area * (1 - tol), exclusive_area * (1 + tol)
        near = [r for r in rows if lo <= (r.exclusive_area or 0) <= hi]
    else:
        near = rows

    # fallback: 면적 조건으로 표본이 3개 미만이면 시군구 전체로 완화
    if len(near) < 3 and rows:
        near = rows
        used_fallback = True

    prices = _unit_prices(near)
    if not prices:
        return CompStats(0, None, None, used_fallback=used_fallback)
    return CompStats(
        n=len(prices),
        unit_price_mean=statistics.fmean(prices),
        unit_price_median=statistics.median(prices),
        used_fallback=used_fallback,
    )
