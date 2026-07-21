"""적정가(추정 시세) 예측 모델.

설계 원칙 (요청서 3.0 — 표본이 좁으므로 반드시 단순 모델부터):
  1) 표본 수십~백:   헤도닉 로그선형 회귀 (LinearRegression)
  2) 표본 수백 이상: RandomForestRegressor 로 전환 (CV로 개선 확인 후에만)
  3) 표본 수천 이상: XGBoost/DNN 검토 (그 전엔 시도 금지)
  단계 전환은 교차검증 성능이 실제로 개선될 때만. 개선 없으면 더 단순한 모델 유지.

표본 부족은 모델 고도화보다 '데이터 확장'으로 우선 해결한다:
  → 국토부 실거래가(빌라+아파트)를 폭넓게 학습에 사용 (RealTransaction).

가격은 로그변환 후 학습하고, 원단위 복원 시 스미어링 추정(Duan's smearing)으로
로그→원 변환의 체계적 과소추정(Jensen 부등식)을 보정한다.

최종 raw 적정가 = 헤도닉 예측 ⊕ comps(실거래 단가) 를 comps 표본수로 신뢰도 가중평균
(AVM의 confidence-weighted 조합 개념, 요청서 §8).
"""
from __future__ import annotations

import math
import warnings
from dataclasses import dataclass, field
from datetime import date

import numpy as np
import pandas as pd
from sqlalchemy import select
from sqlalchemy.orm import Session

from .comps import CompStats, area_bucket, get_comp_stats
from .config import settings
from .db.models import RealTransaction
from .molit import recent_year_months

# 요청서 3.1의 피처 스키마 (인터페이스 고정). 헤도닉 시세 모델은 이 중 구조/위치 변수를 쓰고,
# failed_count/appraisal 은 경매 결과(낙찰) 특성이라 시세 자체와는 독립적 →
# 그 예측력은 (a) 표본이 쌓인 뒤의 auction-trained 상위 단계 모델과
# (b) calibration(예측-낙찰가 격차 보정)에서 실현된다.  (README 설계노트 참고)
NUMERIC_FEATURES = ["exclusive_area", "floor", "total_floor", "building_age_years", "land_area"]
CATEGORICAL_FEATURES = ["lawd_cd", "building_type"]

MODEL_VERSION = "hedonic-v1"


def smearing_factor(residuals: np.ndarray) -> float:
    """Duan(1983) smearing estimate: E[exp(resid)] 를 표본평균으로 추정."""
    if residuals.size == 0:
        return 1.0
    return float(np.mean(np.exp(residuals)))


def _building_age_years(built_year: int | None, today: date | None = None) -> float:
    today = today or date.today()
    if not built_year:
        return 5.0  # 미상 시 완만한 기본값
    return max(0.0, today.year - built_year)


def build_feature_row(property_data: dict, today: date | None = None) -> dict:
    """물건 dict → 모델 피처 dict (구조/위치 변수)."""
    bt = property_data.get("building_type") or "빌라"
    # 빌라 계열은 하나로 묶어 실거래(연립다세대)와 정합
    bt_norm = "빌라" if any(k in bt for k in ("다세대", "연립", "빌라")) else bt
    return {
        "exclusive_area": float(property_data.get("exclusive_area") or 0.0),
        "floor": float(property_data.get("floor") or 0),
        "total_floor": float(property_data.get("total_floor") or 0),
        "land_area": float(property_data.get("land_area") or 0.0),
        "building_age_years": _building_age_years(property_data.get("built_year"), today),
        "lawd_cd": str(property_data.get("lawd_cd") or "unknown"),
        "building_type": bt_norm,
    }


@dataclass
class FairPriceModel:
    """헤도닉 시세 추정기 (실거래가 학습)."""

    pipeline: object | None = None
    smear: float = 1.0
    resid_std: float = 0.0  # 로그공간 잔차 표준편차 (분위수/보수적 밸류에이션용)
    stage: str = "none"  # none/linear/rf/xgb
    n_train: int = 0
    cv_rmse: float | None = None
    model_version: str = MODEL_VERSION
    today: date | None = None

    # ---------- 학습 데이터 ----------
    def _transactions_to_frame(self, session: Session) -> pd.DataFrame:
        rows = list(session.scalars(select(RealTransaction)))
        recs = []
        for r in rows:
            if not r.exclusive_area or r.deal_amount <= 0:
                continue
            recs.append(
                {
                    "exclusive_area": r.exclusive_area,
                    "floor": float(r.floor or 0),
                    "total_floor": 0.0,  # 실거래엔 총층 정보 없음 → 0
                    "land_area": 0.0,  # 실거래엔 대지권 없음 → 0
                    "building_age_years": _building_age_years(r.built_year, self.today),
                    "lawd_cd": r.lawd_cd,
                    "building_type": "빌라" if r.building_type in ("빌라", "연립", "다세대") else r.building_type,
                    "y_log": math.log(r.deal_amount),
                }
            )
        return pd.DataFrame.from_records(recs)

    # ---------- 파이프라인 빌더 ----------
    def _make_pipeline(self, kind: str):
        from sklearn.compose import ColumnTransformer
        from sklearn.linear_model import LinearRegression
        from sklearn.pipeline import Pipeline
        from sklearn.preprocessing import OneHotEncoder, StandardScaler

        pre = ColumnTransformer(
            transformers=[
                ("num", StandardScaler(), NUMERIC_FEATURES),
                ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_FEATURES),
            ]
        )
        if kind == "linear":
            est = LinearRegression()
        elif kind == "rf":
            from sklearn.ensemble import RandomForestRegressor

            est = RandomForestRegressor(n_estimators=300, min_samples_leaf=2, random_state=0, n_jobs=-1)
        elif kind == "xgb":  # pragma: no cover - 표본 수천 이상에서만
            from xgboost import XGBRegressor

            est = XGBRegressor(n_estimators=400, max_depth=4, learning_rate=0.05, subsample=0.8)
        else:
            raise ValueError(kind)
        return Pipeline([("pre", pre), ("est", est)])

    def _cv_rmse(self, kind: str, X: pd.DataFrame, y: np.ndarray) -> float:
        from sklearn.model_selection import cross_val_score

        k = min(5, max(2, len(y) // 10))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            scores = cross_val_score(
                self._make_pipeline(kind), X, y, cv=k, scoring="neg_root_mean_squared_error"
            )
        return float(-scores.mean())

    # ---------- 학습 ----------
    def fit(self, session: Session) -> "FairPriceModel":
        df = self._transactions_to_frame(session)
        self.n_train = len(df)
        if self.n_train < 20:
            # 표본이 너무 적으면 학습하지 않고 comps 폴백에 의존
            self.stage = "none"
            self.pipeline = None
            return self

        X = df[NUMERIC_FEATURES + CATEGORICAL_FEATURES]
        y = df["y_log"].to_numpy()

        # 단계 선택: 표본 규모 상한 안에서 CV로 실제 개선을 확인
        candidates = ["linear"]
        if self.n_train >= 300:
            candidates.append("rf")
        # xgb 는 수천 이상에서만, 그리고 rf보다 나을 때만 (여기선 후보로만)
        scored = {k: self._cv_rmse(k, X, y) for k in candidates}
        # 더 복잡한 모델은 '유의하게' 나을 때만 채택 (2% 이상 개선)
        best = "linear"
        if "rf" in scored and scored["rf"] < scored["linear"] * 0.98:
            best = "rf"
        self.stage = best
        self.cv_rmse = scored[best]

        pipe = self._make_pipeline(best)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            pipe.fit(X, y)
        resid = y - pipe.predict(X)
        self.smear = smearing_factor(resid)
        self.resid_std = float(np.std(resid))
        self.pipeline = pipe
        return self

    def conservative_factor(self, quantile: float) -> float:
        """로그정규 가정하에 point 대비 분위수 배율. quantile<0.5 → <1 (보수적).

        가격 ~ logN(mu, sigma) 이므로 quantile_τ / median = exp(z_τ · sigma).
        (median 대비 배율이지만 point가 median에 가깝다는 근사로 point에 곱해 사용.)
        """
        from statistics import NormalDist

        if self.resid_std <= 0:
            return 1.0
        z = NormalDist().inv_cdf(quantile)
        return math.exp(z * self.resid_std)

    # ---------- 예측 ----------
    def _hedonic_price(self, property_data: dict) -> float | None:
        if self.pipeline is None:
            return None
        row = build_feature_row(property_data, self.today)
        X = pd.DataFrame([{k: row[k] for k in NUMERIC_FEATURES + CATEGORICAL_FEATURES}])
        log_pred = float(self.pipeline.predict(X)[0])
        return math.exp(log_pred) * self.smear  # 스미어링 편향보정

    def is_fitted(self) -> bool:
        return self.pipeline is not None


def _comps_price(comp: CompStats, area: float | None) -> float | None:
    if not area or comp.unit_price_median is None:
        return None
    return comp.unit_price_median * area


def predict_fair_price(
    property_data: dict,
    session: Session | None = None,
    model: FairPriceModel | None = None,
    comp_stats: CompStats | None = None,
    value_quantile: float | None = None,
) -> float:
    """보정 전(raw) 적정가 예측치 반환. (요청서 3.2 인터페이스)

    조합: 헤도닉 시세 예측 ⊕ comps(실거래 단가) 를 comps 표본수로 신뢰도 가중.
    폴백 순서: (헤도닉+comps) → comps만 → 헤도닉만 → 감정가 기반 휴리스틱.

    value_quantile: 지정하면(예: 0.3) 보수적 분위수로 시세를 하향 → 비대칭 손실 방지.
    """
    area = property_data.get("exclusive_area")

    # comps 통계 확보
    if comp_stats is None and session is not None:
        comp_stats = get_comp_stats(
            session,
            property_data.get("lawd_cd"),
            area,
            recent_yms=recent_year_months(settings.comps_recent_months),
        )
    comp_stats = comp_stats or CompStats(0, None, None, used_fallback=False)

    hedonic = model._hedonic_price(property_data) if (model and model.is_fitted()) else None
    comps = _comps_price(comp_stats, area)

    # 보수적 분위수 배율 (모델 잔차 기반)
    qf = model.conservative_factor(value_quantile) if (model and value_quantile is not None) else 1.0

    if hedonic is not None and comps is not None:
        # AVM 신뢰도 가중: comps 표본이 많을수록 comps 쪽 가중 ↑
        n0 = 8.0
        w_comps = comp_stats.n / (comp_stats.n + n0)
        return (w_comps * comps + (1 - w_comps) * hedonic) * qf
    if comps is not None:
        return comps * qf
    if hedonic is not None:
        return hedonic * qf

    # 최후 폴백: 감정가/최저가 기반 (과의존 주의 — 데이터 없을 때만)
    appraisal = property_data.get("appraisal_price")
    if appraisal:
        return float(appraisal) * 0.9
    min_bid = property_data.get("min_bid_price")
    if min_bid:
        return float(min_bid)
    return 0.0
