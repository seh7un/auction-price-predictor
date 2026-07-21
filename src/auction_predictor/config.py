"""전역 설정. 환경변수로 오버라이드 가능."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path

# 프로젝트 루트 (src/auction_predictor/config.py 기준 3단계 위)
ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data"
DATA_DIR.mkdir(exist_ok=True)


@dataclass(frozen=True)
class Settings:
    # --- DB ---
    # SQLite로 시작하되, 추후 Postgres로 이전 가능하도록 URL만 바꾸면 되게 설계.
    db_url: str = os.getenv("AUCTION_DB_URL", f"sqlite:///{DATA_DIR / 'auction.db'}")

    # --- 필터링 ---
    # "준공 3년 이하": 오늘 기준 built_year >= (올해 - MAX_BUILDING_AGE_YEARS)
    max_building_age_years: int = int(os.getenv("MAX_BUILDING_AGE_YEARS", "3"))
    # 대상 건물 용도 (빌라 계열)
    villa_building_types: tuple[str, ...] = (
        "다세대주택",
        "다세대",
        "연립주택",
        "연립",
        "빌라",
    )

    # --- 국토부(MOLIT) 실거래가 Open API ---
    # data.go.kr 에서 발급받은 서비스키를 환경변수로 주입.
    molit_service_key: str | None = os.getenv("MOLIT_SERVICE_KEY")
    molit_villa_endpoint: str = os.getenv(
        "MOLIT_VILLA_ENDPOINT",
        "https://apis.data.go.kr/1613000/RTMSDataSvcRHTrade/getRTMSDataSvcRHTrade",
    )
    molit_apt_endpoint: str = os.getenv(
        "MOLIT_APT_ENDPOINT",
        "https://apis.data.go.kr/1613000/RTMSDataSvcAptTradeDev/getRTMSDataSvcAptTradeDev",
    )

    # --- 스크래핑 예의(politeness) ---
    request_delay_sec: float = float(os.getenv("REQUEST_DELAY_SEC", "2.0"))
    user_agent: str = os.getenv(
        "SCRAPER_USER_AGENT",
        "auction-price-predictor/0.1 (research; contact: you@example.com)",
    )

    # --- calibration ---
    # 지역 보정치를 신뢰하기 위한 최소 표본 수 (미만이면 global fallback)
    calibration_min_samples: int = int(os.getenv("CALIBRATION_MIN_SAMPLES", "5"))

    # --- 입찰(EV 최적화) ---
    # 낙찰 시 부대비용률(취득세·명도·등기 등)을 낙찰가 대비 근사. EV 계산의 마진에서 차감.
    bid_cost_rate: float = float(os.getenv("BID_COST_RATE", "0.06"))
    # 안전마진(margin of safety): '시세의 (1-m) 이하로만 산다'는 하드 상한.
    # 한국 부동산 경매는 1차가격(기일입찰) 방식이라 낙찰 시 '내 입찰가'를 그대로 지불 →
    # 공격적으로 쓰면 마진이 바로 깎인다. 이 상한이 과매수를 방지한다.
    bid_min_margin_rate: float = float(os.getenv("BID_MIN_MARGIN_RATE", "0.15"))

    # --- 실거래가 매칭 파라미터 ---
    # 매물 전용면적 ± 이 비율(%)에 드는 실거래를 comparables로 사용
    comps_area_tolerance_pct: float = float(os.getenv("COMPS_AREA_TOL_PCT", "20"))
    # 최근 N개월 이내 실거래만 사용
    comps_recent_months: int = int(os.getenv("COMPS_RECENT_MONTHS", "18"))

    def built_year_cutoff(self, today: date | None = None) -> int:
        today = today or date.today()
        return today.year - self.max_building_age_years


settings = Settings()
