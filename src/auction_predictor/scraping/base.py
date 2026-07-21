"""수집 소스 추상 인터페이스.

경매 데이터 소스는 사이트마다 접근 정책/약관이 다르므로, 하나의 인터페이스 뒤에
여러 구현(공식 API / 상용 사이트 / 오프라인 샘플)을 꽂을 수 있게 한다.

새 소스를 추가하려면 AuctionSource를 상속해 fetch_raw / parse 를 구현하고,
반드시 preflight()가 True인지 확인한 뒤 수집한다.
"""
from __future__ import annotations

import abc
from dataclasses import dataclass, field


@dataclass
class RawItem:
    case_no: str
    source: str
    content_type: str  # html / json
    raw_content: str


class AuctionSource(abc.ABC):
    """경매 물건 데이터 소스."""

    name: str = "base"

    @abc.abstractmethod
    def preflight(self) -> bool:
        """수집 전 접근 허용 여부 확인(robots.txt/약관).

        False면 pipeline이 이 소스를 건너뛴다. 오프라인/공식 API 소스는 True 반환 가능.
        """

    @abc.abstractmethod
    def fetch_raw(self, **query) -> list[RawItem]:
        """원본(raw) 레코드 목록을 가져온다. rate-limiting은 구현체 책임."""

    @abc.abstractmethod
    def parse(self, item: RawItem) -> dict:
        """RawItem -> AuctionProperty 필드 dict 로 파싱.

        개인식별정보(임차인 실명 등)는 여기서 마스킹/제거할 것.
        """

    def collect(self, **query) -> tuple[list[RawItem], list[dict]]:
        """편의 메서드: preflight -> fetch -> parse."""
        if not self.preflight():
            raise PermissionError(
                f"[{self.name}] preflight 실패: robots.txt/약관상 수집이 허용되지 않습니다. "
                f"공식 API 또는 공공데이터포털 대체 소스를 사용하세요."
            )
        raw_items = self.fetch_raw(**query)
        parsed = [self.parse(it) for it in raw_items]
        return raw_items, parsed
