"""필터링: 준공 3년 이하 빌라(다세대/연립)만 남긴다.

가능하면 수집 단계(검색옵션)에서 거르되, 여기서는 수집 후 후처리용 순수 함수로 제공.
scraper와 pipeline 양쪽에서 재사용한다.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date

from .config import settings


def normalize_building_type(raw: str | None) -> str | None:
    """'다세대(빌라)', '연립주택' 등 표기 흔들림을 표준값으로 정규화."""
    if not raw:
        return None
    t = raw.strip()
    if any(k in t for k in ("다세대",)):
        return "다세대주택"
    if any(k in t for k in ("연립",)):
        return "연립주택"
    if "빌라" in t:
        return "다세대주택"  # 통상 빌라 = 다세대
    return t


def is_villa(building_type: str | None) -> bool:
    norm = normalize_building_type(building_type)
    return norm in {"다세대주택", "연립주택"} or (
        building_type is not None
        and any(k in building_type for k in settings.villa_building_types)
    )


def is_new_build(built_year: int | None, today: date | None = None) -> bool:
    """준공 3년 이하 여부. built_year가 없으면 False(보수적)."""
    if built_year is None:
        return False
    return built_year >= settings.built_year_cutoff(today)


@dataclass
class FilterResult:
    kept: bool
    reasons: list[str]  # 탈락 사유 (통과 시 빈 리스트)


def evaluate(prop: dict, today: date | None = None) -> FilterResult:
    """단일 물건 dict에 대해 필터 통과 여부와 사유를 반환."""
    reasons: list[str] = []
    if not is_villa(prop.get("building_type")):
        reasons.append(f"빌라 아님(building_type={prop.get('building_type')!r})")
    if not is_new_build(prop.get("built_year"), today):
        reasons.append(
            f"준공 {settings.max_building_age_years}년 초과 또는 미상"
            f"(built_year={prop.get('built_year')!r}, cutoff={settings.built_year_cutoff(today)})"
        )
    return FilterResult(kept=not reasons, reasons=reasons)


def filter_new_villas(props: list[dict], today: date | None = None) -> list[dict]:
    """준공 3년 이하 빌라만 반환."""
    return [p for p in props if evaluate(p, today).kept]
