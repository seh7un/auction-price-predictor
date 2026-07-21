"""자기보정(self-calibration) — 이 프로그램의 핵심.

로직 (요청서 §4):
  gap      = 실제_낙찰가 - 예측_적정가(raw)
  gap_pct  = gap / 예측_적정가(raw)
  correction = mean(gap_pct)   (또는 mean(gap))   ← 과거 오차의 평균으로 향후 예측을 보정
  final    = raw * (1 + correction)               (pct 모드)
           = raw + correction                      (abs 모드)

그룹 단위 관리:
  correction_global      : 전체 평균
  correction_by_region   : 시군구 평균 (표본 N개 이상일 때만, 부족하면 global fallback)
  (area_bucket 그룹도 동일 원리로 지원)

배경: 기상/전력수요 예보의 residual-mean/decaying-average 편향보정과 동일한 표준 기법.
개별 모델의 편향이 일관적이라는 가정하에 과거 오차 평균으로 체계적 보정.
"""
from __future__ import annotations

import statistics
from dataclasses import dataclass

from sqlalchemy import select
from sqlalchemy.orm import Session

from .comps import area_bucket
from .config import settings
from .db.models import CalibrationLog, CorrectionHistory

# ---------------------------------------------------------------------------
# 순수 함수 (DB 불필요 — 단위 테스트 용이)
# ---------------------------------------------------------------------------


def compute_gap(predicted_price: float, actual_price: float) -> tuple[float, float]:
    """(gap, gap_pct) 반환. predicted가 0/음수면 gap_pct는 0으로(0나눗셈 방지)."""
    gap = actual_price - predicted_price
    gap_pct = gap / predicted_price if predicted_price > 0 else 0.0
    return gap, gap_pct


def mean_or_zero(values: list[float]) -> float:
    """표본이 없으면 0.0 (보정 없음)."""
    return statistics.fmean(values) if values else 0.0


def apply_correction(raw_price: float, correction: float, mode: str = "pct") -> float:
    """보정 적용. mode='pct' → raw*(1+c), 'abs' → raw + c."""
    if mode == "pct":
        return raw_price * (1 + correction)
    if mode == "abs":
        return raw_price + correction
    raise ValueError(f"unknown mode: {mode}")


@dataclass
class CorrectionResult:
    value: float  # 실제 적용될 보정치
    mode: str  # pct/abs
    group_type: str  # global/region/area
    group_key: str | None  # 시군구명 등 (global이면 None)
    n_samples: int  # 이 보정치를 만든 표본 수
    fell_back: bool  # 요청 그룹 표본 부족으로 global로 폴백했는지


# ---------------------------------------------------------------------------
# DB 연동
# ---------------------------------------------------------------------------


def update_calibration(
    session: Session,
    case_no: str,
    predicted_price: float,
    actual_price: float,
    region: str | None = None,
    exclusive_area: float | None = None,
) -> CalibrationLog:
    """낙찰 완료 물건의 격차를 calibration_log에 기록(case_no 기준 upsert)."""
    gap, gap_pct = compute_gap(predicted_price, actual_price)
    bucket = area_bucket(exclusive_area)

    existing = session.scalar(select(CalibrationLog).where(CalibrationLog.case_no == case_no))
    if existing:
        existing.predicted_price = predicted_price
        existing.actual_price = actual_price
        existing.gap = gap
        existing.gap_pct = gap_pct
        existing.region = region
        existing.area_bucket = bucket
        entry = existing
    else:
        entry = CalibrationLog(
            case_no=case_no,
            predicted_price=predicted_price,
            actual_price=actual_price,
            gap=gap,
            gap_pct=gap_pct,
            region=region,
            area_bucket=bucket,
        )
        session.add(entry)
    session.flush()
    return entry


def _samples(
    session: Session, region: str | None = None, bucket: str | None = None
) -> list[CalibrationLog]:
    stmt = select(CalibrationLog)
    if region is not None:
        stmt = stmt.where(CalibrationLog.region == region)
    if bucket is not None:
        stmt = stmt.where(CalibrationLog.area_bucket == bucket)
    return list(session.scalars(stmt))


def _corr_value(rows: list[CalibrationLog], mode: str) -> float:
    if mode == "pct":
        return mean_or_zero([r.gap_pct for r in rows])
    return mean_or_zero([r.gap for r in rows])


def get_correction(
    session: Session,
    region: str | None = None,
    min_samples: int | None = None,
    mode: str = "pct",
) -> CorrectionResult:
    """지역 보정치를 우선 사용하되, 표본이 부족하면 global로 폴백.

    (요청서 4.5 의사코드 그대로.)
    """
    min_samples = settings.calibration_min_samples if min_samples is None else min_samples

    if region:
        region_rows = _samples(session, region=region)
        if len(region_rows) >= min_samples:
            return CorrectionResult(
                value=_corr_value(region_rows, mode),
                mode=mode,
                group_type="region",
                group_key=region,
                n_samples=len(region_rows),
                fell_back=False,
            )

    all_rows = _samples(session)
    return CorrectionResult(
        value=_corr_value(all_rows, mode),
        mode=mode,
        group_type="global",
        group_key=None,
        n_samples=len(all_rows),
        fell_back=bool(region),  # region을 원했지만 global로 내려왔으면 True
    )


def recompute_corrections(session: Session) -> list[CorrectionHistory]:
    """전체/지역/면적대 보정치를 재계산하고 스냅샷을 correction_history에 저장.

    새 낙찰 데이터가 들어올 때마다(또는 배치 일 1회) 호출. 스냅샷으로 수렴/과적합 추이 관찰.
    """
    snapshots: list[CorrectionHistory] = []
    all_rows = _samples(session)

    # global
    snapshots.append(
        CorrectionHistory(
            group_type="global",
            group_key=None,
            correction_pct=mean_or_zero([r.gap_pct for r in all_rows]),
            correction_abs=mean_or_zero([r.gap for r in all_rows]),
            n_samples=len(all_rows),
        )
    )

    # region 별
    regions = sorted({r.region for r in all_rows if r.region})
    for reg in regions:
        rows = [r for r in all_rows if r.region == reg]
        snapshots.append(
            CorrectionHistory(
                group_type="region",
                group_key=reg,
                correction_pct=mean_or_zero([r.gap_pct for r in rows]),
                correction_abs=mean_or_zero([r.gap for r in rows]),
                n_samples=len(rows),
            )
        )

    # area_bucket 별
    buckets = sorted({r.area_bucket for r in all_rows if r.area_bucket})
    for b in buckets:
        rows = [r for r in all_rows if r.area_bucket == b]
        snapshots.append(
            CorrectionHistory(
                group_type="area",
                group_key=b,
                correction_pct=mean_or_zero([r.gap_pct for r in rows]),
                correction_abs=mean_or_zero([r.gap for r in rows]),
                n_samples=len(rows),
            )
        )

    session.add_all(snapshots)
    session.flush()
    return snapshots


def latest_corrections(session: Session) -> dict[str, CorrectionHistory]:
    """그룹별 가장 최근 correction_history 스냅샷 (대시보드용)."""
    rows = list(session.scalars(select(CorrectionHistory).order_by(CorrectionHistory.created_at)))
    latest: dict[str, CorrectionHistory] = {}
    for r in rows:
        key = f"{r.group_type}:{r.group_key or ''}"
        latest[key] = r  # 뒤(더 최근)로 덮어씀
    return latest
