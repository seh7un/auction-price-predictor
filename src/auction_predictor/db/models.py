"""SQLAlchemy ORM 모델.

SQLite로 시작하지만 Postgres 이전을 염두에 두고:
- 벤더 종속 타입(예: JSONB) 대신 표준 타입 사용
- 원본 raw는 별도 테이블(RawRecord)에 보관
- 모든 금액은 '원' 단위 정수(BigInteger)
"""
from __future__ import annotations

from datetime import date, datetime, timezone

from sqlalchemy import (
    BigInteger,
    Date,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
    UniqueConstraint,
)
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


class Base(DeclarativeBase):
    pass


class AuctionProperty(Base):
    """경매 물건. case_no가 자연 고유키."""

    __tablename__ = "auction_properties"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    case_no: Mapped[str] = mapped_column(String(64), unique=True, index=True)

    address: Mapped[str | None] = mapped_column(String(512))
    region_sido: Mapped[str | None] = mapped_column(String(32), index=True)
    region_sigungu: Mapped[str | None] = mapped_column(String(64), index=True)
    region_dong: Mapped[str | None] = mapped_column(String(64), index=True)
    # 국토부 API 조회에 필요한 법정동코드 5자리(시군구) — 있으면 저장
    lawd_cd: Mapped[str | None] = mapped_column(String(10), index=True)

    building_type: Mapped[str | None] = mapped_column(String(32), index=True)
    built_year: Mapped[int | None] = mapped_column(Integer, index=True)
    exclusive_area: Mapped[float | None] = mapped_column(Float)  # 전용면적 ㎡
    land_area: Mapped[float | None] = mapped_column(Float)  # 대지권면적 ㎡
    floor: Mapped[int | None] = mapped_column(Integer)
    total_floor: Mapped[int | None] = mapped_column(Integer)

    appraisal_price: Mapped[int | None] = mapped_column(BigInteger)  # 감정가
    min_bid_price: Mapped[int | None] = mapped_column(BigInteger)  # 최저매각가
    failed_count: Mapped[int] = mapped_column(Integer, default=0)  # 유찰 횟수
    auction_date: Mapped[date | None] = mapped_column(Date)  # 매각기일
    sale_status: Mapped[str | None] = mapped_column(String(16), index=True)  # 진행/낙찰/유찰/취하

    winning_bid_price: Mapped[int | None] = mapped_column(BigInteger)  # 낙찰가
    bid_ratio: Mapped[float | None] = mapped_column(Float)  # 낙찰가율

    # 권리분석 요약 텍스트. 개인식별정보(임차인 실명 등)는 저장 금지 — scraper에서 마스킹.
    rights_analysis_note: Mapped[str | None] = mapped_column(Text)

    source: Mapped[str | None] = mapped_column(String(32))  # 데이터 출처
    collected_at: Mapped[datetime] = mapped_column(DateTime, default=_utcnow)

    predictions: Mapped[list["Prediction"]] = relationship(back_populates="property_")

    __table_args__ = (
        Index("ix_prop_region_area", "region_sigungu", "exclusive_area"),
    )


class RawRecord(Base):
    """원본 HTML/JSON 보관 (디버깅/재처리용)."""

    __tablename__ = "raw_records"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    case_no: Mapped[str] = mapped_column(String(64), index=True)
    source: Mapped[str] = mapped_column(String(32))
    content_type: Mapped[str] = mapped_column(String(16), default="html")  # html/json
    raw_content: Mapped[str] = mapped_column(Text)
    fetched_at: Mapped[datetime] = mapped_column(DateTime, default=_utcnow)


class RealTransaction(Base):
    """국토부 실거래가. 빌라뿐 아니라 아파트/오피스텔까지 폭넓게 저장."""

    __tablename__ = "real_transactions"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    lawd_cd: Mapped[str] = mapped_column(String(10), index=True)  # 법정동코드 5자리
    region_dong: Mapped[str | None] = mapped_column(String(64), index=True)
    building_type: Mapped[str] = mapped_column(String(16), index=True)  # 빌라/아파트/오피스텔
    building_name: Mapped[str | None] = mapped_column(String(128))
    exclusive_area: Mapped[float] = mapped_column(Float)  # ㎡
    deal_amount: Mapped[int] = mapped_column(BigInteger)  # 거래금액(원)
    deal_ym: Mapped[str] = mapped_column(String(6), index=True)  # YYYYMM
    built_year: Mapped[int | None] = mapped_column(Integer)
    floor: Mapped[int | None] = mapped_column(Integer)
    collected_at: Mapped[datetime] = mapped_column(DateTime, default=_utcnow)

    __table_args__ = (
        # 동일 거래 중복 방지용 자연키
        UniqueConstraint(
            "lawd_cd", "building_name", "exclusive_area", "deal_amount", "deal_ym", "floor",
            name="uq_real_tx",
        ),
        Index("ix_tx_lookup", "lawd_cd", "building_type", "deal_ym"),
    )


class Prediction(Base):
    """물건별 예측 이력 (raw + 보정 후)."""

    __tablename__ = "predictions"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    case_no: Mapped[str] = mapped_column(ForeignKey("auction_properties.case_no"), index=True)
    predicted_price_raw: Mapped[float] = mapped_column(Float)
    correction_mode: Mapped[str] = mapped_column(String(8), default="pct")  # pct/abs
    correction_used: Mapped[float] = mapped_column(Float, default=0.0)
    correction_group: Mapped[str | None] = mapped_column(String(64))  # 어떤 그룹 보정치를 썼는지
    final_predicted_price: Mapped[float] = mapped_column(Float)
    model_version: Mapped[str | None] = mapped_column(String(32))
    created_at: Mapped[datetime] = mapped_column(DateTime, default=_utcnow)

    property_: Mapped[AuctionProperty] = relationship(back_populates="predictions")


class CalibrationLog(Base):
    """예측-실제 격차 누적 로그 (self-calibration의 원천 데이터)."""

    __tablename__ = "calibration_log"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    case_no: Mapped[str] = mapped_column(String(64), index=True)
    predicted_price: Mapped[float] = mapped_column(Float)
    actual_price: Mapped[float] = mapped_column(Float)
    gap: Mapped[float] = mapped_column(Float)  # actual - predicted
    gap_pct: Mapped[float] = mapped_column(Float)  # gap / predicted
    region: Mapped[str | None] = mapped_column(String(64), index=True)  # 시군구
    area_bucket: Mapped[str | None] = mapped_column(String(16), index=True)  # 면적대 그룹
    created_at: Mapped[datetime] = mapped_column(DateTime, default=_utcnow)

    __table_args__ = (
        # 한 사건은 calibration_log에 1회만 (재계산 upsert)
        UniqueConstraint("case_no", name="uq_calib_case"),
    )


class CorrectionHistory(Base):
    """보정치 재계산 스냅샷 — 수렴/과적합 추이 관찰용."""

    __tablename__ = "correction_history"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    group_type: Mapped[str] = mapped_column(String(16), index=True)  # global/region/area
    group_key: Mapped[str | None] = mapped_column(String(64), index=True)  # 시군구명 등, global이면 None
    correction_pct: Mapped[float] = mapped_column(Float)  # mean(gap_pct)
    correction_abs: Mapped[float] = mapped_column(Float)  # mean(gap)
    n_samples: Mapped[int] = mapped_column(Integer)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=_utcnow, index=True)
