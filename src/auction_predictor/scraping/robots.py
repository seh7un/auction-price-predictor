"""robots.txt 사전 점검 유틸.

스크래핑 대상 URL이 robots.txt상 허용되는지 확인한다.
네트워크가 없거나 robots.txt를 못 읽으면 '불허(보수적)'로 판단한다.
※ robots.txt 통과가 곧 이용약관 허용을 의미하지는 않는다. 약관은 별도로 사람이 확인할 것.
"""
from __future__ import annotations

from urllib.parse import urlparse
from urllib.robotparser import RobotFileParser

from ..config import settings


def is_allowed(url: str, user_agent: str | None = None, timeout: float = 5.0) -> bool:
    ua = user_agent or settings.user_agent
    parsed = urlparse(url)
    if not parsed.scheme or not parsed.netloc:
        return False
    robots_url = f"{parsed.scheme}://{parsed.netloc}/robots.txt"
    rp = RobotFileParser()
    rp.set_url(robots_url)
    try:
        rp.read()  # 네트워크 필요
    except Exception:
        # robots.txt를 확인할 수 없으면 보수적으로 불허
        return False
    return rp.can_fetch(ua, url)
