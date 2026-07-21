from datetime import date

from auction_predictor.filtering import (
    evaluate,
    filter_new_villas,
    is_new_build,
    is_villa,
    normalize_building_type,
)

TODAY = date(2026, 7, 21)


def test_normalize_building_type():
    assert normalize_building_type("다세대(빌라)") == "다세대주택"
    assert normalize_building_type("연립주택") == "연립주택"
    assert normalize_building_type("빌라") == "다세대주택"
    assert normalize_building_type("아파트") == "아파트"
    assert normalize_building_type(None) is None


def test_is_villa():
    assert is_villa("다세대주택")
    assert is_villa("연립")
    assert is_villa("빌라")
    assert not is_villa("아파트")
    assert not is_villa(None)


def test_is_new_build_cutoff():
    # 2026 기준 준공 3년 이하 = 2023년 이상
    assert is_new_build(2023, TODAY)
    assert is_new_build(2026, TODAY)
    assert not is_new_build(2022, TODAY)
    assert not is_new_build(None, TODAY)  # 미상은 보수적 제외


def test_evaluate_reasons():
    apt = {"building_type": "아파트", "built_year": 2025}
    res = evaluate(apt, TODAY)
    assert not res.kept
    assert any("빌라 아님" in r for r in res.reasons)

    old_villa = {"building_type": "다세대주택", "built_year": 2015}
    res = evaluate(old_villa, TODAY)
    assert not res.kept
    assert any("준공" in r for r in res.reasons)

    good = {"building_type": "빌라", "built_year": 2024}
    assert evaluate(good, TODAY).kept


def test_filter_new_villas():
    props = [
        {"case_no": "1", "building_type": "빌라", "built_year": 2025},
        {"case_no": "2", "building_type": "아파트", "built_year": 2025},
        {"case_no": "3", "building_type": "연립주택", "built_year": 2010},
        {"case_no": "4", "building_type": "다세대주택", "built_year": 2024},
    ]
    kept = filter_new_villas(props, TODAY)
    assert {p["case_no"] for p in kept} == {"1", "4"}
