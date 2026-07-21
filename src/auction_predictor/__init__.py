"""신축 빌라 경매 낙찰가 예측 + 자기보정 파이프라인."""
from pathlib import Path

from dotenv import load_dotenv

# 프로젝트 .env가 쉘에 이미 설정된 값(예: 다른 용도의 전역 export)보다 우선한다.
load_dotenv(Path(__file__).resolve().parents[2] / ".env", override=True)

__version__ = "0.1.0"
