"""2단계 분리 모델 — 경매 할인율(유효가치 → 낙찰가) 모델.

1단계(시세 V)는 실거래가 헤도닉 모델(prediction.py)이 담당.
2단계(이 모듈)는 '유효가치 대비 낙찰가 비율' d = winning / V_eff 를 예측한다.
  - V_eff = 시세 − 인수보증금 − 불확실성 haircut (risk.py)
  - d 는 주로 유찰 횟수·리스크·지역의 함수 (요청서가 강조한 failed_count가 여기서 산다)
  - 기대낙찰가 Ŵ = V_eff × d

이렇게 리스크(1회성 부담)와 경매 동학(반복적 할인)을 분리하면 각 성분이 더 안정적으로
추정되어, 단일 flat correction보다 편향·분산이 준다. flat correction은 이 모델의
'전역 평균' 특수케이스다.
"""
from __future__ import annotations

import statistics
import warnings
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sqlalchemy import select
from sqlalchemy.orm import Session

from .comps import area_bucket
from .db.models import AuctionProperty
from .extraction import RuleBasedExtractor
from .prediction import FairPriceModel, predict_fair_price
from .risk import RightsRisk, effective_value, parse_rights

# 학습은 과거 낙찰 데이터 전체(대량)를 순회하므로, 전역 LLM 토글과 무관하게
# 항상 규칙기반으로 리스크 피처를 뽑는다. LLM은 새로 분석하려는 물건 1건에만 쓴다.
_TRAIN_EXTRACTOR = RuleBasedExtractor()

_NUM = ["failed_count", "risk_score", "exclusive_area"]
_CAT = ["region"]
_MIN_TRAIN = 20
_RF_THRESHOLD = 150  # 이 이상이면 RandomForest, 아니면 Ridge (단계적 복잡도)


def _features(prop_data: dict, risk: RightsRisk) -> dict:
    return {
        "failed_count": float(prop_data.get("failed_count") or 0),
        "risk_score": float(risk.risk_score),
        "exclusive_area": float(prop_data.get("exclusive_area") or 0.0),
        "region": prop_data.get("region_sigungu") or "unknown",
    }


@dataclass
class DiscountModel:
    pipeline: object | None = None
    fallback_ratio: float = 0.82  # 표본 부족 시 기본 할인율
    n_train: int = 0
    stage: str = "none"  # none/const/ridge/rf

    def _prop_dict(self, p: AuctionProperty) -> dict:
        return {
            "case_no": p.case_no, "region_sigungu": p.region_sigungu, "lawd_cd": p.lawd_cd,
            "building_type": p.building_type, "built_year": p.built_year,
            "exclusive_area": p.exclusive_area, "land_area": p.land_area,
            "floor": p.floor, "total_floor": p.total_floor, "failed_count": p.failed_count,
            "appraisal_price": p.appraisal_price, "min_bid_price": p.min_bid_price,
            "rights_analysis_note": p.rights_analysis_note,
        }

    def fit(self, session: Session, value_model: FairPriceModel) -> "DiscountModel":
        sold = list(
            session.scalars(
                select(AuctionProperty).where(
                    AuctionProperty.sale_status == "낙찰",
                    AuctionProperty.winning_bid_price.is_not(None),
                )
            )
        )
        recs = []
        ratios = []
        for p in sold:
            data = self._prop_dict(p)
            v = predict_fair_price(data, session=session, model=value_model)  # 시세(point)
            risk = parse_rights(p.rights_analysis_note, extractor=_TRAIN_EXTRACTOR)
            v_eff = effective_value(v, risk)
            if v_eff <= 0:
                continue
            d = p.winning_bid_price / v_eff
            if not (0.4 < d < 1.3):  # 이상치 제거
                continue
            row = _features(data, risk)
            row["y"] = d
            recs.append(row)
            ratios.append(d)

        self.n_train = len(recs)
        if self.n_train == 0:
            self.stage = "none"
            return self
        self.fallback_ratio = float(statistics.fmean(ratios))
        if self.n_train < _MIN_TRAIN:
            self.stage = "const"  # 전역 평균 할인율 (flat correction과 동치)
            self.pipeline = None
            return self

        df = pd.DataFrame.from_records(recs)
        X, y = df[_NUM + _CAT], df["y"].to_numpy()
        self.pipeline = self._make_pipeline("rf" if self.n_train >= _RF_THRESHOLD else "ridge")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            self.pipeline.fit(X, y)
        self.stage = "rf" if self.n_train >= _RF_THRESHOLD else "ridge"
        return self

    def _make_pipeline(self, kind: str):
        from sklearn.compose import ColumnTransformer
        from sklearn.linear_model import Ridge
        from sklearn.pipeline import Pipeline
        from sklearn.preprocessing import OneHotEncoder, StandardScaler

        pre = ColumnTransformer(
            [("num", StandardScaler(), _NUM), ("cat", OneHotEncoder(handle_unknown="ignore"), _CAT)]
        )
        if kind == "rf":
            from sklearn.ensemble import RandomForestRegressor

            est = RandomForestRegressor(n_estimators=250, min_samples_leaf=3, random_state=0, n_jobs=-1)
        else:
            est = Ridge(alpha=1.0)
        return Pipeline([("pre", pre), ("est", est)])

    def is_ready(self) -> bool:
        return self.stage != "none"

    def predict_ratio(self, prop_data: dict, risk: RightsRisk) -> float:
        if self.pipeline is None:
            return self.fallback_ratio
        row = _features(prop_data, risk)
        X = pd.DataFrame([{k: row[k] for k in _NUM + _CAT}])
        d = float(self.pipeline.predict(X)[0])
        return min(1.25, max(0.5, d))
