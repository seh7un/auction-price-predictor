"""2단계 할인모델 + 보수적 분위수 밸류에이션 테스트."""
from datetime import date

import pytest

from auction_predictor.discount import DiscountModel
from auction_predictor.pipeline import run_full, train_model
from auction_predictor.prediction import predict_fair_price
from auction_predictor.scraping import SampleAuctionSource

TODAY = date(2026, 7, 21)


def _prep(session, n=300):
    run_full(session, SampleAuctionSource(n=n, seed=7, today=TODAY), mode="pct", today=TODAY)
    return train_model(session, today=TODAY)


def test_conservative_quantile_lowers_value(session):
    model = _prep(session)
    from sqlalchemy import select
    from auction_predictor.db.models import AuctionProperty
    from auction_predictor.pipeline import _prop_to_dict

    p = session.scalars(select(AuctionProperty)).first()
    data = _prop_to_dict(p)
    point = predict_fair_price(data, session=session, model=model)
    cons = predict_fair_price(data, session=session, model=model, value_quantile=0.3)
    # 30퍼센타일은 point(≈median)보다 보수적으로 낮아야 한다
    assert 0 < cons < point
    # 상위 분위는 반대로 높다
    high = predict_fair_price(data, session=session, model=model, value_quantile=0.7)
    assert high > point


def test_discount_model_trains_and_predicts(session):
    model = _prep(session, n=400)
    dm = DiscountModel().fit(session, model)
    assert dm.is_ready()
    assert dm.n_train > 20
    # 할인율 예측은 합리적 범위(0.5~1.25)로 클립
    from auction_predictor.risk import parse_rights

    d = dm.predict_ratio({"failed_count": 1, "exclusive_area": 40, "region_sigungu": "서울특별시 강서구"},
                         parse_rights("임차인 없음"))
    assert 0.5 <= d <= 1.25


def test_discount_model_fallback_when_few_samples(session):
    # 낙찰 데이터가 없으면 stage=none, fallback_ratio 사용
    dm = DiscountModel()
    from auction_predictor.risk import parse_rights

    assert not dm.is_ready()
    assert dm.predict_ratio({"failed_count": 0}, parse_rights(None)) == pytest.approx(dm.fallback_ratio)


def test_risk_aware_bid_reduces_value_for_risky(session):
    model = _prep(session, n=400)
    dm = DiscountModel().fit(session, model)
    from auction_predictor.bidding import recommend_bid

    clean = {"case_no": "c", "region_sigungu": "서울특별시 강서구", "lawd_cd": "11500",
             "building_type": "빌라", "built_year": 2024, "exclusive_area": 45, "floor": 3,
             "total_floor": 5, "failed_count": 0, "min_bid_price": 100_000_000,
             "rights_analysis_note": "임차인 없음(소유자 점유)."}
    risky = dict(clean, case_no="r",
                 rights_analysis_note="대항력 있는 임차인. 보증금 1억5,000만원 전액 매수인 인수.")

    rc = recommend_bid(session, clean, model, discount_model=dm)
    rr = recommend_bid(session, risky, model, discount_model=dm)
    # 동일 물건이라도 인수보증금이 있으면 유효가치·추천 입찰가가 낮아야 한다
    assert rr.value < rc.value
    assert rr.optimal_bid < rc.optimal_bid
