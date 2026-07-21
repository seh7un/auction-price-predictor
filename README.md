# 신축 빌라 경매 낙찰가 예측 + 자기보정(self-calibration)

법원 부동산 경매 물건 중 **준공 3년 이하 신축 빌라(다세대/연립)**의 적정가(추정 시세)를 예측하고,
과거 예측치와 실제 낙찰가의 격차를 누적해 **자기보정 로직**으로 정확도를 계속 개선하는 파이프라인.

```
수집(Scraping) → 필터(준공3년↓ 빌라) → 예측(적정가) → 보정(gap 평균으로 self-calibration)
```

## 빠른 시작

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

cp .env.example .env                      # 0) API 키 설정 (선택, 없어도 오프라인으로 전부 동작)

python scripts/init_db.py                 # 1) DB 스키마 생성
python scripts/run_pipeline.py --source sample   # 2) 오프라인 샘플로 전체 파이프라인 실행
streamlit run app/streamlit_app.py        # 3) 대시보드

pytest                                    # 단위/통합 테스트
```

> 네트워크/API 키 없이도 `SampleAuctionSource`(결정론적 합성 데이터)로 전 과정을 돌려볼 수 있다.

## API 키 관리 (`.env`)
`ANTHROPIC_API_KEY`(권리분석 LLM 추출), `MOLIT_SERVICE_KEY`(국토부 실거래가)는 `.env`로 관리한다.
`cp .env.example .env` 후 값을 채우면, `auction_predictor` 패키지 최초 import 시 자동 로드된다
(`src/auction_predictor/__init__.py`). `.env`는 `.gitignore`에 등록되어 커밋되지 않는다.

### 실 API 호출 범위 — 비용/시간 통제
대시보드에서 **실제 외부 API(MOLIT·Claude)는 "🔍 단건 분석(경매번호)" 탭에서만 호출된다.**
- 사이드바 "샘플로 파이프라인 실행"(배치)과 "📋 신규 물건 예측" 탭은 키가 있어도 **항상** 오프라인 샘플/규칙기반만 사용 — 수백 건을 한 번에 돌릴 때 API 비용·지연(호출당 예의상 딜레이 포함)이 누적되는 것을 막기 위함.
- "단건 분석" 탭은 사건번호 하나를 지정하면 그 물건의 **법정동 1곳**만 MOLIT로 조회하고(배치 대비 호출 수 대폭 감소), LLM 토글이 켜져 있으면 그 물건의 권리분석 텍스트 1건만 Claude로 추출한다.
- MOLIT 응답 중 일부 건물유형(예: 아파트) 엔드포인트가 활용신청 미승인 등으로 실패해도, 나머지 데이터로 계속 진행하고 화면에 실패 내역을 표시한다(`ingest_molit`의 `on_error` 콜백).

## 실데이터 연동
- **국토부 실거래가**: [data.go.kr](https://www.data.go.kr)에서 서비스키 발급 후(연립다세대·아파트 API는 **각각 별도 활용신청** 필요) `.env`의 `MOLIT_SERVICE_KEY`에 등록.
- **경매 소스**: `src/auction_predictor/scraping/README.md`의 법적 가이드를 따라
  `CourtAuctionSource`를 구현(robots.txt/약관 확인 필수). 미구현 상태에서는 "단건 분석" 탭에서
  사건번호와 물건 정보를 직접 입력해 분석할 수 있다.

## 구조
```
src/auction_predictor/
  config.py         전역 설정(환경변수 오버라이드)
  db/               SQLAlchemy 모델 + 세션 (SQLite→Postgres 이전 고려)
  scraping/         수집 소스 인터페이스 + robots 점검 + 샘플/법원 소스
  molit/            국토부 실거래가 Open API 클라이언트(+오프라인 샘플)
  comps.py          실거래 comparables 매칭(면적/기간/지역)
  extraction.py     권리분석 정보추출(IE/NER): 타입 엔티티+스팬+신뢰도+검토라우팅, 규칙/LLM 백엔드
  risk.py           권리분석 리스크 → 유효가치(인수보증금·haircut 차감)
  discount.py       2단계 할인모델(유효가치→낙찰가, 유찰횟수·리스크 함수)
  bidding.py        EV/ROI 최적 입찰가 + 안전마진 + 낙찰확률 분포
  filtering.py      준공3년 이하 빌라 필터
  prediction.py     헤도닉 시세 모델(단계적) + 스미어링 + AVM 가중 blend
  calibration.py    ★ 자기보정: gap→correction, 그룹별/폴백/재계산 스냅샷
  pipeline.py       엔드투엔드 오케스트레이션
app/streamlit_app.py  대시보드 (아래 탭 구성 참고)
scripts/              init_db / run_pipeline / backtest / eval_* CLI
tests/                pytest
```

### 대시보드 탭 구성
1. **📋 신규 물건 예측** — DB에 적재된 물건 전체를 일괄 예측·입찰추천 (오프라인/규칙기반 고정)
2. **📈 Calibration 현황** — 누적 표본, 그룹별 correction, 예측오차 분포·수렴 추이
3. **🔬 백테스팅** — 낙찰 완료 물건을 시간순으로 재생하며 no-lookahead 자기보정 검증
4. **🔍 단건 분석(경매번호)** — 사건번호 하나만 지정해 MOLIT·Claude 실 API를 그 물건에 한정해 호출

## 예측 모델 (요청서 §3.0 준수)
표본이 좁으므로 **단순 모델부터**:
1. 수십~백: 헤도닉 **로그선형 회귀**
2. 수백↑: **RandomForest** (교차검증으로 개선 확인 시에만 전환)
3. 수천↑: XGBoost/DNN 검토

- `FairPriceModel.fit()`이 표본 규모에 따라 후보를 CV로 비교하고, **더 복잡한 모델은 2% 이상 개선될 때만** 채택.
- 로그→원 복원 시 **Duan's smearing** 편향보정 적용(Jensen 부등식 과소추정 방지).
- 최종 raw 적정가 = 헤도닉 예측 ⊕ comps(실거래 단가)를 **comps 표본수로 신뢰도 가중평균**(AVM 개념).

### 설계 노트 — `failed_count`/`appraisal`의 위치
요청서 3.1은 유찰 횟수·감정가를 피처로 포함하라고 명시한다. 그런데 **적정가=시세**는 유찰 횟수와 무관하고
(정상 실거래엔 유찰 개념이 없음), 유찰 횟수가 강한 예측력을 갖는 대상은 **낙찰 결과**다.
따라서 이 구현에서 유찰 횟수의 예측력은 **calibration(예측 시세 → 실제 낙찰가 격차 보정)** 단계와
표본이 충분히 쌓인 뒤의 auction-trained 상위 모델에서 실현된다. 피처 스키마(`build_feature_row`)에는
필드가 유지되어 인터페이스는 요청서와 호환된다. (calibration을 유찰 횟수 그룹으로 확장하는 것도 용이 — `calibration.py` 참고)

## 자기보정 로직 (요청서 §4 — 핵심)
```
gap        = 실제_낙찰가 - 예측_적정가(raw)
gap_pct    = gap / 예측_적정가(raw)
correction = mean(gap_pct)            # 또는 mean(gap) (abs 모드)
final      = raw * (1 + correction)   # pct
           = raw + correction         # abs
```
- **그룹 관리**: `global` / `region`(시군구) / `area`(면적대). 지역 표본이 `min_samples`(기본 5) 미만이면 **global로 폴백**.
- 새 낙찰 데이터가 들어올 때마다 `recompute_corrections()`로 재계산하고 **스냅샷**을 남겨 수렴/과적합 추이 관찰.
- 배치: `scripts/run_pipeline.py`를 cron/APScheduler로 일 1회 호출.

## 면책
예측치는 **투자 참고용**이며 법적 효력이 없다. 실제 입찰 판단 책임은 이용자에게 있다.
개인정보(임차인 실명 등)는 수집·저장하지 않는다.
