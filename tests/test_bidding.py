"""EV 최적 입찰가 단위 테스트."""
from datetime import date

import pytest

from auction_predictor.bidding import ErrorModel, optimal_bid, recommend_bid, win_probability
from auction_predictor.pipeline import run_full, train_model
from auction_predictor.scraping import SampleAuctionSource

TODAY = date(2026, 7, 21)


def test_win_probability_monotonic_in_bid():
    err = ErrorModel(samples=[], sigma=0.1)
    w_hat = 100.0
    probs = [win_probability(b, w_hat, err) for b in range(50, 150, 5)]
    # 입찰가가 오를수록 낙찰확률은 단조 증가
    assert all(b <= a for a, b in zip(probs[1:], probs[:-1])) or all(
        probs[i] <= probs[i + 1] for i in range(len(probs) - 1)
    )
    # Ŵ에 정확히 입찰하면 약 50%
    assert win_probability(w_hat, w_hat, err) == pytest.approx(0.5, abs=0.02)


def test_win_probability_empirical_cdf():
    err = ErrorModel(samples=[-0.2, -0.1, 0.0, 0.1, 0.2, 0.3, -0.05, 0.05], sigma=0.15)
    # bid = Ŵ*1.25 → e<=0.25 인 표본 비율 (0.3만 초과)
    p = win_probability(125.0, 100.0, err)
    assert p == pytest.approx(7 / 8)


def test_optimal_bid_between_floor_and_value():
    err = ErrorModel(samples=[], sigma=0.1)
    rec = optimal_bid(value=100.0, w_hat=80.0, err=err, min_bid=60.0, cost_rate=0.06)
    assert rec.do_bid
    assert 60.0 <= rec.optimal_bid <= 100.0
    assert 0.0 <= rec.win_prob <= 1.0
    assert rec.expected_value > 0


def test_optimal_bid_pass_when_overpriced():
    # 시세보다 최저가가 높으면(고평가) 어떤 입찰가도 EV<0 → 보류
    err = ErrorModel(samples=[], sigma=0.05)
    rec = optimal_bid(value=100.0, w_hat=130.0, err=err, min_bid=125.0, cost_rate=0.06)
    assert rec.do_bid is False


def test_higher_cost_lowers_optimal_bid():
    err = ErrorModel(samples=[], sigma=0.1)
    low = optimal_bid(100.0, 80.0, err, min_bid=50.0, cost_rate=0.02)
    high = optimal_bid(100.0, 80.0, err, min_bid=50.0, cost_rate=0.12)
    # 비용이 커지면 마진이 줄어 더 보수적으로(낮게) 입찰
    assert high.optimal_bid <= low.optimal_bid + 1e-6


def test_safety_margin_caps_bid_and_raises_margin_rate():
    err = ErrorModel(samples=[], sigma=0.1)
    base = optimal_bid(100.0, 80.0, err, min_bid=50.0, cost_rate=0.06, min_margin_rate=0.0)
    safe = optimal_bid(100.0, 80.0, err, min_bid=50.0, cost_rate=0.06, min_margin_rate=0.25)
    # 안전마진을 걸면 더 낮게 입찰하고, 목표 마진율은 최소 25% 이상 확보
    assert safe.optimal_bid <= base.optimal_bid + 1e-6
    assert safe.margin_rate >= 0.25 - 1e-6
    # 마진율이 높아진 대신 낙찰확률은 낮아진다
    assert safe.win_prob <= base.win_prob + 1e-6


def test_safety_margin_pass_when_floor_too_high():
    err = ErrorModel(samples=[], sigma=0.05)
    # 최저가가 (안전마진 20% 적용 시) 목표 상한보다 높으면 → 보류
    rec = optimal_bid(100.0, 90.0, err, min_bid=88.0, cost_rate=0.06, min_margin_rate=0.20)
    assert rec.do_bid is False
    assert "안전마진" in rec.reason


def test_roi_objective_bids_no_higher_than_ev():
    err = ErrorModel(samples=[-0.15, -0.05, 0.0, 0.05, 0.1, 0.2, -0.1, 0.15], sigma=0.12)
    ev = optimal_bid(100.0, 80.0, err, min_bid=50.0, cost_rate=0.06, objective="ev")
    roi = optimal_bid(100.0, 80.0, err, min_bid=50.0, cost_rate=0.06, objective="roi")
    # ROI(수익률) 목적은 EV(총수익)보다 높게 부르지 않는다
    assert roi.optimal_bid <= ev.optimal_bid + 1e-6


def test_recommend_bid_integration(session):
    run_full(session, SampleAuctionSource(n=200, seed=7, today=TODAY), mode="pct", today=TODAY)
    model = train_model(session, today=TODAY)
    from sqlalchemy import select
    from auction_predictor.db.models import AuctionProperty

    p = session.scalars(
        select(AuctionProperty).where(AuctionProperty.sale_status == "진행중")
    ).first()
    rec = recommend_bid(session, p, model, mode="pct")
    assert rec.value > 0
    assert rec.w_hat > 0
    # 경매 할인 덕에 EV 최적 낙찰확률은 50%보다 높게 형성되는 경향
    assert 0.0 < rec.win_prob <= 1.0
