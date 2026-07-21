"""국토교통부(MOLIT) 실거래가 공개 Open API 클라이언트.

- 공식/무료 API (data.go.kr). 서비스키는 환경변수 MOLIT_SERVICE_KEY 로 주입.
- 연립다세대(빌라) + 아파트 매매 실거래를 폭넓게 수집해 RealTransaction 테이블에 저장.
- 서비스키가 없으면 fetch_sample()로 결정론적 오프라인 데이터를 만들어 파이프라인을 돌릴 수 있다.

API 스펙(요약): 요청 파라미터 LAWD_CD(법정동코드 5자리), DEAL_YMD(YYYYMM).
응답은 XML. 거래금액은 '만원' 단위 문자열(콤마 포함).
"""
from __future__ import annotations

import random
import time
from dataclasses import dataclass
from datetime import date

from ..config import settings


@dataclass
class TxRecord:
    lawd_cd: str
    region_dong: str | None
    building_type: str  # 빌라/아파트/오피스텔
    building_name: str | None
    exclusive_area: float
    deal_amount: int  # 원
    deal_ym: str  # YYYYMM
    built_year: int | None
    floor: int | None


def _yyyymm(d: date) -> str:
    return f"{d.year}{d.month:02d}"


def recent_year_months(months: int, today: date | None = None) -> list[str]:
    today = today or date.today()
    out: list[str] = []
    y, m = today.year, today.month
    for _ in range(months):
        out.append(f"{y}{m:02d}")
        m -= 1
        if m == 0:
            m, y = 12, y - 1
    return out


class MolitClient:
    def __init__(self, service_key: str | None = None):
        self.service_key = service_key if service_key is not None else settings.molit_service_key

    # ---------- 실제 API ----------
    def fetch(self, lawd_cd: str, deal_ym: str, building: str = "빌라") -> list[TxRecord]:  # pragma: no cover - 네트워크
        """단일 (법정동, 년월) 실거래 조회. building='빌라'|'아파트'."""
        if not self.service_key:
            raise RuntimeError(
                "MOLIT_SERVICE_KEY가 없습니다. data.go.kr에서 발급하거나 fetch_sample()을 사용하세요."
            )
        import requests
        from xml.etree import ElementTree as ET

        endpoint = settings.molit_villa_endpoint if building == "빌라" else settings.molit_apt_endpoint
        params = {
            "serviceKey": self.service_key,
            "LAWD_CD": lawd_cd,
            "DEAL_YMD": deal_ym,
            "numOfRows": "1000",
            "pageNo": "1",
        }
        resp = requests.get(
            endpoint, params=params, headers={"User-Agent": settings.user_agent}, timeout=15
        )
        resp.raise_for_status()
        time.sleep(settings.request_delay_sec)  # 예의상 딜레이
        return self._parse_xml(resp.text, lawd_cd, deal_ym, building)

    @staticmethod
    def _txt(item, *tags: str) -> str | None:
        """여러 후보 태그명 중 먼저 잡히는 값(공백 제거)."""
        for tag in tags:
            el = item.find(tag)
            if el is not None and el.text:
                return el.text.strip()
        return None

    def _parse_xml(self, xml_text: str, lawd_cd: str, deal_ym: str, building: str) -> list[TxRecord]:
        from xml.etree import ElementTree as ET

        root = ET.fromstring(xml_text)
        out: list[TxRecord] = []
        for item in root.iter("item"):
            amount_raw = self._txt(item, "dealAmount", "거래금액")
            area_raw = self._txt(item, "excluUseAr", "전용면적")
            if not amount_raw or not area_raw:
                continue
            try:
                deal_amount = int(amount_raw.replace(",", "").strip()) * 10_000  # 만원 -> 원
                area = float(area_raw)
            except ValueError:
                continue
            built = self._txt(item, "buildYear", "건축년도")
            floor = self._txt(item, "floor", "층")
            out.append(
                TxRecord(
                    lawd_cd=lawd_cd,
                    region_dong=self._txt(item, "umdNm", "법정동"),
                    building_type=building,
                    building_name=self._txt(item, "mhouseNm", "aptNm", "연립다세대", "아파트"),
                    exclusive_area=area,
                    deal_amount=deal_amount,
                    deal_ym=deal_ym,
                    built_year=int(built) if built and built.isdigit() else None,
                    floor=int(floor) if floor and floor.lstrip("-").isdigit() else None,
                )
            )
        return out

    # ---------- 오프라인 샘플 ----------
    def fetch_sample(
        self, lawd_cd: str, deal_ym: str, building: str = "빌라", seed: int | None = None
    ) -> list[TxRecord]:
        """서비스키 없이 결정론적 실거래 표본을 만든다 (파이프라인 검증용)."""
        rng = random.Random(hash((lawd_cd, deal_ym, building, seed)) & 0xFFFFFFFF)
        # 지역별 단가(만원/㎡) 대략치
        unit = {
            "11500": 800, "11380": 740, "28237": 480, "41190": 530, "41110": 570,
        }.get(lawd_cd, 600)
        if building == "아파트":
            unit = int(unit * 1.25)
        n = rng.randint(6, 18)
        out: list[TxRecord] = []
        for _ in range(n):
            area = round(rng.uniform(29, 72), 2)
            price = int(area * unit * 10_000 * rng.uniform(0.9, 1.12))
            out.append(
                TxRecord(
                    lawd_cd=lawd_cd,
                    region_dong=None,
                    building_type=building,
                    building_name=None,
                    exclusive_area=area,
                    deal_amount=price,
                    deal_ym=deal_ym,
                    built_year=rng.randint(date.today().year - 5, date.today().year),
                    floor=rng.randint(1, 7),
                )
            )
        return out
