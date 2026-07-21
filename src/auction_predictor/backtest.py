"""Walk-forward(순차) 백테스트.

낙찰 완료 물건만 매각기일 순으로 정렬한 뒤, 온라인 방식으로:
  1) '지금까지 쌓인 보정치'만으로 다음 물건을 예측 (미래 정보 미사용 = no lookahead)
  2) 예측가(보정 후)와 실제 낙찰가의 오차 %를 기록
  3) 그 물건의 raw 격차를 보정 표본에 추가하고 correction 재계산
  → 다음 물건에 반영

이렇게 하면 보정치가 학습되면서 예측 오차가 어떻게 수렴하는지 관찰할 수 있다.

주의(요청서 4.1 준수):
  - correction을 만드는 격차는 항상 '보정 전(raw)' 예측 대비로 계산 → 순수 편향을 추정.
  - 그래프에 찍는 '예측 오차'는 '보정 후(final)' 예측 대비 → 보정이 실제로 정확도를 높이는지 측정.
  - 헤도닉 시세 모델(실거래가 학습)은 고정하고, 온라인으로 학습되는 것은 correction 뿐.
"""
from __future__ import annotations

import statistics
from collections import defaultdict
from dataclasses import dataclass
from datetime import date

from sqlalchemy import select
from sqlalchemy.orm import Session

from .calibration import apply_correction, compute_gap, mean_or_zero
from .config import settings
from .db.models import AuctionProperty
from .pipeline import _prop_to_dict
from .prediction import FairPriceModel, predict_fair_price


@dataclass
class BacktestStep:
    idx: int  # 순서 (1부터)
    case_no: str
    auction_date: date | None
    region: str | None
    raw: float  # 보정 전 예측
    correction_used: float  # 이 시점의 보정치 (이전 표본들로만 계산)
    group_used: str  # global/region
    final: float  # 보정 후 예측
    actual: float  # 실제 낙찰가
    err_pct_corrected: float  # (final - actual)/actual  — 보정 후 오차
    err_pct_raw: float  # (raw - actual)/actual        — 보정 안 했을 때 오차
    n_samples_before: int  # 이 예측에 쓰인 누적 보정 표본 수


@dataclass
class BacktestReport:
    steps: list[BacktestStep]
    mode: str
    grouping: str
    final_correction_global: float
    final_correction_by_region: dict[str, float]
    mape_raw: float  # 보정 전 평균절대오차%
    mape_corrected: float  # 보정 후 평균절대오차%
    mae_pct_improvement: float  # 개선율(%)

    def summary(self) -> str:
        lines = [
            f"백테스트 결과 (mode={self.mode}, grouping={self.grouping}, N={len(self.steps)}건)",
            f"  최종 global 보정치      : {self.final_correction_global:+.4f} ({self.final_correction_global:+.2%})",
            f"  보정 전 MAPE            : {self.mape_raw:.2%}",
            f"  보정 후 MAPE            : {self.mape_corrected:.2%}",
            f"  → 오차 개선율           : {self.mae_pct_improvement:+.1f}%",
        ]
        if self.final_correction_by_region:
            lines.append("  지역별 최종 보정치:")
            for reg, c in sorted(self.final_correction_by_region.items()):
                lines.append(f"    - {reg:<16} {c:+.2%}")
        return "\n".join(lines)


def _sold_sorted(session: Session, start_date: date | None) -> list[AuctionProperty]:
    stmt = (
        select(AuctionProperty)
        .where(
            AuctionProperty.sale_status == "낙찰",
            AuctionProperty.winning_bid_price.is_not(None),
            AuctionProperty.auction_date.is_not(None),
        )
        .order_by(AuctionProperty.auction_date.asc(), AuctionProperty.case_no.asc())
    )
    rows = list(session.scalars(stmt))
    if start_date:
        rows = [r for r in rows if r.auction_date and r.auction_date >= start_date]
    return rows


def run_backtest(
    session: Session,
    model: FairPriceModel,
    mode: str = "pct",
    grouping: str = "global",  # global | region
    min_samples: int | None = None,
    start_date: date | None = None,
) -> BacktestReport:
    """순차 백테스트 실행.

    grouping='region'이면 지역 표본이 min_samples 이상일 때 지역 보정치를, 아니면 global로 폴백.
    """
    min_samples = settings.calibration_min_samples if min_samples is None else min_samples
    sold = _sold_sorted(session, start_date)

    global_gaps: list[float] = []  # raw 기준 gap_pct(또는 gap) 누적
    region_gaps: dict[str, list[float]] = defaultdict(list)
    steps: list[BacktestStep] = []

    for i, p in enumerate(sold, start=1):
        data = _prop_to_dict(p)
        raw = predict_fair_price(data, session=session, model=model)
        actual = float(p.winning_bid_price)
        if raw <= 0 or actual <= 0:
            continue

        # --- 이전 표본들로만 correction 결정 (no lookahead) ---
        region = p.region_sigungu
        group_used = "global"
        corr = mean_or_zero(global_gaps)
        n_before = len(global_gaps)
        if grouping == "region" and len(region_gaps[region]) >= min_samples:
            corr = mean_or_zero(region_gaps[region])
            group_used = "region"
            n_before = len(region_gaps[region])

        final = apply_correction(raw, corr, mode)

        err_corrected = (final - actual) / actual
        err_raw = (raw - actual) / actual

        steps.append(
            BacktestStep(
                idx=i,
                case_no=p.case_no,
                auction_date=p.auction_date,
                region=region,
                raw=raw,
                correction_used=corr,
                group_used=group_used,
                final=final,
                actual=actual,
                err_pct_corrected=err_corrected,
                err_pct_raw=err_raw,
                n_samples_before=n_before,
            )
        )

        # --- 이 물건의 raw 격차를 보정 표본에 추가 (다음 스텝부터 반영) ---
        gap, gap_pct = compute_gap(raw, actual)
        value = gap_pct if mode == "pct" else gap
        global_gaps.append(value)
        if region:
            region_gaps[region].append(value)

    mape_raw = mean_or_zero([abs(s.err_pct_raw) for s in steps])
    mape_corr = mean_or_zero([abs(s.err_pct_corrected) for s in steps])
    improvement = ((mape_raw - mape_corr) / mape_raw * 100.0) if mape_raw > 0 else 0.0

    return BacktestReport(
        steps=steps,
        mode=mode,
        grouping=grouping,
        final_correction_global=mean_or_zero(global_gaps),
        final_correction_by_region={r: mean_or_zero(g) for r, g in region_gaps.items() if g},
        mape_raw=mape_raw,
        mape_corrected=mape_corr,
        mae_pct_improvement=improvement,
    )
