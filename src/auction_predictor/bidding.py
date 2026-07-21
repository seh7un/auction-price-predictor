"""EV(기대수익) 최적 입찰가 산정.

목표는 '승률'이 아니라 '기대수익'의 최대화:

    최적_입찰가 b* = argmax_b  P(낙찰 | b) × (시세가치 V - b×(1+비용률))

구성:
  - V (가치)      : raw 적정가(헤도닉 시세). 낙찰받으면 손에 넣는 자산의 가치.
  - Ŵ (기대낙찰가) : raw × (1+correction). 낙찰가의 점추정(중앙값).
  - P(낙찰 | b)   : 경매에서 우리 입찰가 b가 최고가일 확률 = P(실제낙찰가 ≤ b).
                    과거 보정 잔차 e_i=(실제-Ŵ)/Ŵ 의 경험적 분포로 CDF를 추정.
  - 비용률        : 취득세·명도·등기 등 부대비용 근사 (config.bid_cost_rate).

핵심 직관(승자의 저주 방지): b를 올리면 낙찰확률↑·마진↓. 둘을 곱한 EV가 최대인 지점이
'딱 알맞게 공격적인' 입찰가다. 어떤 물건은 최적 EV<0 → 아예 입찰하지 않는 게 정답.
"""
from __future__ import annotations

import math
import statistics
from dataclasses import dataclass

from sqlalchemy import select
from sqlalchemy.orm import Session

from .calibration import get_correction
from .config import settings
from .db.models import CalibrationLog
from .prediction import FairPriceModel, predict_fair_price

_DEFAULT_SIGMA = 0.12  # 표본 부족 시 낙찰가 상대오차 표준편차 기본값


def _normal_cdf(z: float) -> float:
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


@dataclass
class ErrorModel:
    """보정 후 낙찰가 상대오차 e=(실제-Ŵ)/Ŵ 의 분포."""

    samples: list[float]  # 경험적 표본 (충분하면 이걸 사용)
    sigma: float  # 정규근사용 표준편차 (표본 부족 시)

    def cdf(self, e: float) -> float:
        """P(오차 ≤ e). 표본 8개 이상이면 경험적 CDF, 아니면 정규근사."""
        if len(self.samples) >= 8:
            return sum(1 for s in self.samples if s <= e) / len(self.samples)
        if self.sigma <= 0:
            return 1.0 if e >= 0 else 0.0
        return _normal_cdf(e / self.sigma)


def build_error_model(
    session: Session, region: str | None = None, mode: str = "pct"
) -> ErrorModel:
    """calibration_log에서 '보정 후' 상대오차 분포를 만든다.

    각 로그의 raw 예측을 현재 correction으로 보정한 Ŵ_i 대비 실제 낙찰가의 상대오차:
        e_i = (actual_i - Ŵ_i) / Ŵ_i,   Ŵ_i = predicted_i × (1 + corr)
    """
    corr = get_correction(session, region=region, mode="pct").value
    rows = list(session.scalars(select(CalibrationLog)))
    es: list[float] = []
    for r in rows:
        w_hat = r.predicted_price * (1 + corr)
        if w_hat > 0:
            es.append((r.actual_price - w_hat) / w_hat)
    sigma = statistics.pstdev(es) if len(es) >= 2 else _DEFAULT_SIGMA
    return ErrorModel(samples=es, sigma=sigma or _DEFAULT_SIGMA)


def win_probability(bid: float, w_hat: float, err: ErrorModel) -> float:
    """입찰가 bid로 낙찰될 확률 = P(실제낙찰가 ≤ bid).

    실제낙찰가 = Ŵ×(1+e) ≤ bid  ⟺  e ≤ bid/Ŵ − 1
    """
    if w_hat <= 0:
        return 0.0
    return err.cdf(bid / w_hat - 1.0)


@dataclass
class BidRecommendation:
    value: float  # V: 추정 시세(가치)
    w_hat: float  # 기대 낙찰가(점추정)
    min_bid: float | None
    cost_rate: float
    objective: str  # ev / roi
    min_margin_rate: float  # 안전마진(하드 상한) — 이보다 마진이 얇은 입찰은 배제
    optimal_bid: float  # 목적함수 최대 입찰가 (보류면 참고용, do_bid=False)
    win_prob: float  # 최적가에서의 낙찰확률
    margin_if_win: float  # 낙찰 시 순마진 = V − b×(1+cost)
    margin_rate: float  # 마진율 = margin_if_win / V
    roi_if_win: float  # 자본수익률 = margin_if_win / (b×(1+cost))
    expected_value: float  # EV = win_prob × margin_if_win
    do_bid: bool  # 입찰 권장 여부
    reason: str  # 보류 사유 등
    curve: list[tuple[float, float, float, float]]  # (bid, win_prob, ev, margin_rate)


def optimal_bid(
    value: float,
    w_hat: float,
    err: ErrorModel,
    min_bid: float | None = None,
    cost_rate: float | None = None,
    objective: str = "ev",  # ev(총 기대수익) | roi(기대 자본수익률)
    min_margin_rate: float = 0.0,  # 안전마진: 낙찰 시 마진율이 이 값 미만이면 입찰 배제
    n_grid: int = 200,
) -> BidRecommendation:
    """목적함수를 최대화하는 입찰가 탐색 (그리드 서치).

    - objective='ev' : P(낙찰)×마진 최대화 (총 기대수익, 공격적)
    - objective='roi': P(낙찰)×마진/투입자본 최대화 (건당 수익률 중시 → 더 낮게 입찰)
    - min_margin_rate: '시세의 (1-m) 이하로만 산다'는 하드 상한. 자동으로 입찰가 천장을 씌운다.
    """
    cost_rate = settings.bid_cost_rate if cost_rate is None else cost_rate

    def margin(b: float) -> float:
        return value - b * (1 + cost_rate)

    def capital(b: float) -> float:
        return b * (1 + cost_rate)

    # 안전마진 상한: margin/value >= m  ⟺  b <= value(1-m)/(1+cost)
    b_cap = value * (1 - min_margin_rate) / (1 + cost_rate) if min_margin_rate > 0 else float("inf")

    lo = max(min_bid or 0.0, 0.4 * w_hat)
    hi = min(max(value, w_hat * 1.3, (min_bid or 0.0) * 1.05), b_cap)

    def _build(b: float, do_bid: bool, reason: str) -> BidRecommendation:
        p = win_probability(b, w_hat, err)
        m = margin(b)
        return BidRecommendation(
            value=value, w_hat=w_hat, min_bid=min_bid, cost_rate=cost_rate,
            objective=objective, min_margin_rate=min_margin_rate,
            optimal_bid=b, win_prob=p, margin_if_win=m,
            margin_rate=m / value if value else 0.0,
            roi_if_win=m / capital(b) if capital(b) > 0 else 0.0,
            expected_value=p * m, do_bid=do_bid, reason=reason, curve=[],
        )

    # 안전마진 상한이 최저입찰가보다 낮으면: 원하는 마진으로는 살 수 없는 물건 → 보류
    if hi <= lo:
        rec = _build(max(min_bid or lo, 0.0), do_bid=False,
                     reason=f"안전마진 {min_margin_rate:.0%} 충족 불가(최저가가 목표가보다 높음)")
        return rec

    curve: list[tuple[float, float, float, float]] = []
    best = None  # (score, b, p, m)
    for i in range(n_grid + 1):
        b = lo + (hi - lo) * i / n_grid
        p = win_probability(b, w_hat, err)
        m = margin(b)
        if objective == "roi":
            cap = capital(b)
            score = p * m / cap if cap > 0 else -1e18
        else:  # ev
            score = p * m
        curve.append((b, p, p * m, m / value if value else 0.0))
        if best is None or score > best[0]:
            best = (score, b, p, m)

    _, b_star, p_star, m_star = best
    do_bid = m_star > 0 and p_star > 0
    reason = "" if do_bid else "기대수익 음수 또는 낙찰확률 0 → 보류"
    rec = _build(b_star, do_bid, reason)
    rec.curve = curve
    return rec


def recommend_bid(
    session: Session,
    prop,
    model: FairPriceModel,
    mode: str = "pct",
    cost_rate: float | None = None,
    objective: str = "ev",
    min_margin_rate: float = 0.0,
    discount_model=None,
    value_quantile: float | None = None,
    extractor=None,
) -> BidRecommendation:
    """물건 하나에 대한 최적 입찰가 추천.

    두 경로:
      - discount_model 제공(2단계): value=유효가치 V_eff(리스크 반영), Ŵ=V_eff×할인율.
        value_quantile 지정 시 시세를 보수적 분위수로 하향(비대칭 손실 방지).
      - 미제공(레거시): value=시세 V, Ŵ=V×(1+flat correction). (리스크/분위수 미적용)

    extractor를 넘기면 권리분석 추출 시 전역 기본 추출기 대신 그 추출기를 강제로 사용한다.
    """
    from .pipeline import _prop_to_dict
    from .risk import effective_value, parse_rights

    data = _prop_to_dict(prop) if hasattr(prop, "case_no") else dict(prop)
    # _prop_to_dict가 권리분석 노트를 포함하지 않으므로 원본 객체에서 보강
    note = getattr(prop, "rights_analysis_note", None) or data.get("rights_analysis_note")
    region = data.get("region_sigungu")

    v_market = predict_fair_price(data, session=session, model=model, value_quantile=value_quantile)

    if discount_model is not None and discount_model.is_ready():
        risk = parse_rights(note, extractor=extractor)
        value = effective_value(v_market, risk)  # 유효가치(리스크 차감)
        d = discount_model.predict_ratio(data, risk)
        w_hat = value * d
    else:
        value = v_market
        corr = get_correction(session, region=region, mode=mode).value
        w_hat = value * (1 + corr) if mode == "pct" else value + corr

    err = build_error_model(session, region=region, mode=mode)
    return optimal_bid(
        value, w_hat, err, min_bid=data.get("min_bid_price"),
        cost_rate=cost_rate, objective=objective, min_margin_rate=min_margin_rate,
    )
