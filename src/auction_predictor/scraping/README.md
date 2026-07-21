# 수집(scraping) 모듈 — 법적/윤리 가이드

## 반드시 지킬 것
1. **robots.txt 확인**: 새 소스는 `preflight()`에서 `robots.is_allowed()`로 자동 점검한다.
   통과하지 못하면 `collect()`가 `PermissionError`를 던져 수집을 막는다.
2. **이용약관(ToS)은 사람이 직접 확인**: robots.txt 통과 ≠ 약관 허용. 자동수집 금지 사이트는 사용하지 말 것.
3. **공식 API 우선**: 국토부 실거래가(`molit`)는 공식 무료 Open API. 경매도 공공/공식 데이터가 있으면 우선.
4. **rate-limiting**: 요청 사이 `settings.request_delay_sec`(기본 2초) 대기. User-Agent 명시.
5. **개인정보 저장 금지**: 임차인 실명 등 특정 개인 식별정보는 `parse()`에서 마스킹/제거. (샘플 소스 참고: "임차인 ○○○")

## 소스 추가하는 법
`AuctionSource`를 상속해 아래 3개를 구현:
- `preflight() -> bool` : 접근 허용 여부
- `fetch_raw(**query) -> list[RawItem]` : 원본 수집 (rate-limit 준수)
- `parse(item) -> dict` : `AuctionProperty` 필드 dict로 변환 (개인정보 마스킹)

그다음 `pipeline.ingest_auctions(session, YourSource(...))` 로 연결하면 필터/저장/보정까지 자동.

## 제공 소스
- `SampleAuctionSource` : 오프라인 결정론적 합성 데이터. 네트워크·키 없이 전체 파이프라인 검증용. `preflight=True`.
- `CourtAuctionSource`  : 실제 법원경매 사이트 골격(스텁). robots.txt 자동점검 + 구현 자리표시자.
  대법원 법원경매정보(courtauction.go.kr)는 동적 페이지라 Playwright가 필요할 수 있으나,
  **자동수집이 약관상 허용되는지 먼저 확인**한 뒤에만 구현할 것.
