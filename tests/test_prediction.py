import math

import numpy as np
import pytest

from auction_predictor.comps import CompStats, area_bucket
from auction_predictor.prediction import (
    FairPriceModel,
    build_feature_row,
    predict_fair_price,
    smearing_factor,
)


def test_area_bucket():
    assert area_bucket(30) == "~33"
    assert area_bucket(40) == "33-45"
    assert area_bucket(50) == "45-60"
    assert area_bucket(70) == "60+"
    assert area_bucket(None) == "unknown"


def test_smearing_factor_ge_one_for_symmetric_resid():
    # 대칭 잔차에서 스미어링 계수는 1보다 크다(볼록성). → 로그복원 과소추정 보정
    resid = np.array([-0.2, -0.1, 0.0, 0.1, 0.2])
    assert smearing_factor(resid) > 1.0
    assert smearing_factor(np.array([])) == 1.0


def test_build_feature_row_villa_normalized():
    row = build_feature_row(
        {"building_type": "다세대주택", "exclusive_area": 40, "floor": 3, "built_year": 2024, "lawd_cd": "11500"},
        today=__import__("datetime").date(2026, 7, 21),
    )
    assert row["building_type"] == "빌라"
    assert row["building_age_years"] == 2.0
    assert row["exclusive_area"] == 40.0


def test_predict_fair_price_comps_only():
    # 모델 없이 comps만으로 예측: unit_price_median * area
    comp = CompStats(n=10, unit_price_mean=8_000_000, unit_price_median=8_000_000, used_fallback=False)
    price = predict_fair_price(
        {"case_no": "x", "exclusive_area": 40, "lawd_cd": "11500"},
        session=None,
        model=None,
        comp_stats=comp,
    )
    assert price == pytest.approx(8_000_000 * 40)


def test_predict_fair_price_fallback_to_appraisal():
    # comps도 모델도 없으면 감정가*0.9
    price = predict_fair_price(
        {"case_no": "x", "exclusive_area": 40, "appraisal_price": 300_000_000},
        session=None,
        model=None,
        comp_stats=CompStats(0, None, None, False),
    )
    assert price == pytest.approx(270_000_000)


def test_predict_fair_price_zero_when_no_info():
    price = predict_fair_price(
        {"case_no": "x"}, session=None, model=None, comp_stats=CompStats(0, None, None, False)
    )
    assert price == 0.0


def test_model_confidence_weighted_blend():
    # comps n이 클수록 comps 쪽으로 가중된다
    class _FakeModel(FairPriceModel):
        def _hedonic_price(self, property_data):
            return 100.0

        def is_fitted(self):
            return True

    model = _FakeModel()
    # comps price = 10 * 20 = 200
    comp_small = CompStats(n=1, unit_price_mean=10, unit_price_median=10, used_fallback=False)
    comp_big = CompStats(n=100, unit_price_mean=10, unit_price_median=10, used_fallback=False)
    data = {"case_no": "x", "exclusive_area": 20}

    p_small = predict_fair_price(data, model=model, comp_stats=comp_small)
    p_big = predict_fair_price(data, model=model, comp_stats=comp_big)
    # 표본 많을수록 comps(200)에 가까워지고, 적으면 hedonic(100)에 가까워진다
    assert 100 < p_small < p_big < 200
