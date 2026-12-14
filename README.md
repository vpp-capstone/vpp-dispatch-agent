# JEJU FLOW

## 제주 배전망 ESS 사업 참여 판단 및 운영 최적화 시스템

제주 VPP 사업자가 **배전망 ESS 사업에 참여해도 되는지**, 참여한다면 **어떤 ESS를 선택하고 어떻게 운영해야 하는지**를 예측·최적화·모의 정산·20년 경제성 분석으로 지원합니다.

[프로젝트 Wiki](http://cscp2.sogang.ac.kr/CSE4187/index.php/A%2B) · [시연 영상](https://youtu.be/_TXig1eXjeM) · [대시보드 실행 안내](docs/react_dashboard.md) · [기술 문서](#상세-문서)

> 모든 수치는 공개자료와 프로젝트 가정에 따른 모의 결과입니다. 실제 정산금이나 수익을 보장하지 않습니다.

---

## 프로젝트가 답하는 질문

1. 정부지원을 고려했을 때 이 배전망 ESS 사업에 참여해도 되는가?
2. 참여한다면 어떤 ESS를 선택하고 어떻게 운영해야 손실을 줄일 수 있는가?

JEJU FLOW는 제주 태양광 발전량과 하루전 SMP를 향후 48시간 예측하고, 선로·ESS 제약을 반영해 판매·충방전 계획을 세웁니다. 이후 2025년 실측자료로 실행과 정산을 모의하고, 그 결과를 20년 현금흐름으로 확장해 설비별 참여 타당성을 비교합니다.

## 핵심 결과

| 구분 | 결과 |
| --- | ---: |
| 수익 기준 SMP 예측(SPO+) | 대표 조건 20년 NPV <strong>9.01억 → 10.30억 원</strong> |
| 2025년 모의 운영 | 예측오차로 감소한 수입의 <strong>83.3%</strong>를 ESS 실행 조정으로 회복 |
| 2025년 실행 VPP 귀속 수입 | 약 <strong>1억 9,607만 원</strong> |

대표 조건은 신품 BNEF 2025 가격 가정, ESS 2MW/8MWh, 08~18시 판매 상한 2.5MW입니다. 운영 수입과 경제성은 배터리 가격·선로 조건·정산 가정에 따라 달라집니다.

## 사용 흐름

```text
설비·사업성 검토
        ↓
ESS 후보 비교·선택
        ├─ 상세 경제성 PDF 다운로드
        ↓
48시간 예측과 앞 24시간 운영계획 확인
        ↓
실측 기반 실행 현황·기간 재생
        ↓
예상·고정계획 사후·실행 수입 비교
```

- 같은 선로에서 배터리 종류와 ESS 용량별 연간 수입·NPV·IRR·회수기간을 비교합니다.
- 선택한 설비의 판매·충전·방전 계획과 SOC를 시간별로 확인합니다.
- 1일·7일·3개월·1년 단위로 실행 공급량, 충·방전량과 누적 수입을 재생합니다.
- 예측오차의 영향과 ESS 실행 조정으로 회복한 수입을 분리해 보여줍니다.
- 설비 후보를 비교하고 최종 후보를 선택하는 단계에서 분석 기준, 핵심 지표, 용량정산금 시나리오와 20년 현금흐름을 PDF로 내려받을 수 있습니다.

## 시스템 아키텍처

```mermaid
flowchart LR
    subgraph DATA[데이터·조건]
        A[태양광·풍력 발전량]
        B[NOAA GFS 기상예보]
        C[제주 SMP·시장자료]
        D[선로·ESS·경제성 조건]
    end

    subgraph ENGINE[Python 분석 엔진]
        E[발전량 48시간 예측]
        F[SMP 48시간 예측<br/>LightGBM·SPO+]
        G[48시간 Rolling MILP<br/>앞 24시간 확정]
        H[실측 기반 실행·모의 정산]
        I[2025년 연간 백테스트]
        J[20년 경제성 분석]
    end

    subgraph STORE[검산·저장]
        K[CSV·Parquet<br/>재생 아카이브·경제성 결과]
    end

    subgraph SERVICE[사용자 화면]
        L[FastAPI 조회 API]
        M[React·TypeScript<br/>JEJU FLOW]
        N[상세 경제성 PDF]
    end

    A --> E
    B --> E
    B --> F
    C --> F
    D --> G
    E --> G
    F --> G
    G --> H
    C --> H
    H --> I
    I --> J
    D --> J
    J --> K
    I --> K
    K --> L
    L --> M
    L --> N
```

### 분석 경로와 조회 경로의 분리

- **분석 경로:** Python 파이프라인이 예측 → Rolling MILP → 실행·정산 → 경제성 분석을 수행하고 결과를 검산·저장합니다.
- **조회 경로:** FastAPI가 저장 결과를 읽어 React 화면에 전달합니다.
- 대시보드는 요청 시 모델 학습이나 최적화를 다시 실행하지 않으며 실제 설비를 제어하지 않습니다.
- `data/`, `artifacts/`, `config/`, `docs/results/`는 Docker 컨테이너에 읽기 전용으로 연결됩니다.

### 아키텍처와 주요 구현

| 단계 | 주요 구현 | 역할 |
| --- | --- | --- |
| 발전량 예측 | [`src/vpp/generation_forecast/`](src/vpp/generation_forecast/) | 태양광·풍력 48시간 예측 및 평가 |
| 제주 SMP 예측 | [`src/vpp/smp_forecast.py`](src/vpp/smp_forecast.py) | 제주 하루전 SMP 48시간 예측 |
| 수익 기준 학습 | [`src/vpp/spo_forecast.py`](src/vpp/spo_forecast.py) | ESS 운영 손실을 반영한 SPO+ 학습 |
| ESS 운영계획 | [`src/vpp/optimization.py`](src/vpp/optimization.py) | 선로·SOC·충방전 제약을 반영한 Rolling MILP |
| 실측 기반 실행 | [`src/vpp/execution_rolling.py`](src/vpp/execution_rolling.py) | 실측 발전량에 따른 ESS 실행 재조정 |
| 모의 정산 | [`src/vpp/settlement.py`](src/vpp/settlement.py) | 편차 정산과 VPP 귀속 수입 계산 |
| 연간 백테스트 | [`src/vpp/distribution_backtest.py`](src/vpp/distribution_backtest.py) | 2025년 365일 운영 시뮬레이션 |
| 20년 경제성 | [`src/vpp/project_economics.py`](src/vpp/project_economics.py) | NPV·IRR·회수기간·필요 보상액 계산 |
| 조회 API·PDF | [`api/dashboard.py`](api/dashboard.py), [`api/economics_pdf.py`](api/economics_pdf.py) | 저장 결과 조회 및 상세 경제성 PDF 생성 |
| 사용자 화면 | [`frontend/src/`](frontend/src/) | React·TypeScript 기반 JEJU FLOW 대시보드 |

분석 엔진과 사용자 화면을 분리하여, 대시보드는 사전에 계산하고 검산한 결과만 조회합니다. 따라서 화면 요청 시 모델 학습이나 MILP 최적화를 다시 실행하지 않으며 실제 설비도 제어하지 않습니다.

## 핵심 기술

### 1. 발전량 48시간 예측

- 태양광 18개소와 풍력 3개 단지(성산·한경·상명)를 대상으로 향후 48시간 발전량을 예측하는 모델을 각각 개발했습니다.
- 발전소별 소재지를 행정구역 단위로 확인하고, 해당 위치와 가까운 NOAA GFS 기상예보 격자를 연결했습니다.
- 제주 기상예보는 발전소용 5개 격자와 SMP 예측용 남중부 격자 1개를 포함해 총 6개 격자를 수집합니다.
- 태양광 모델에는 일사량·운량·기온·시간·계절 정보를, 풍력 모델에는 80m 풍속·풍향과 시간·계절 정보를 사용했습니다.
- 발전소별 설비용량 차이를 반영하기 위해 발전량을 설비이용률로 변환하여 LightGBM과 OOF 앙상블을 학습한 뒤 발전량으로 복원했습니다.
- 2023~2024년 자료로 모델을 개발하고, 모델 선택에 사용하지 않은 2025년 자료로 평가한 결과 태양광 nMAE 3.94%, 풍력 nMAE 5.67%를 기록했습니다.
- 이렇게 생성한 48시간 발전량 예측 중 정부지원사업의 조건에 해당하는 태양광 5.7MW 예측을 Rolling MILP의 입력으로 연결하여 판매·충전·방전 계획을 수립했습니다.
- 풍력 모델도 개발과 검증을 완료했지만, 이번 배전망 ESS 지원사업이 접속 대기 태양광 5.7MW 연계를 대상으로 하므로 최종 ESS 운영 시뮬레이션에는 태양광만 적용했습니다.

### 2. 수익 기준 SMP 예측(SPO+)

- 일반적인 가격 예측은 평균 오차를 줄이지만, ESS 수익에는 낮과 저녁의 가격 차를 보존하는 것이 중요합니다.
- 같은 LightGBM과 입력 특징을 사용하되, ESS 운영에서 발생하는 의사결정 손실을 학습에 반영하는 SPO+를 적용했습니다.
- 기존 MAE 기준 모델은 2025년 MAE 12.0원/kWh, SPO+ 모델은 12.3원/kWh로 오차가 조금 커졌습니다.
- 그러나 대표 조건의 20년 NPV는 9.01억 원에서 10.30억 원으로 약 1.3억 원 개선되었습니다.
- 즉, 가장 작은 예측오차가 아니라 실제 운영수익과 장기 사업성을 높이는 예측을 선택했습니다.

### 3. 48시간 Rolling MILP 운영계획

- 매일 향후 48시간을 최적화하고 실제 계획에는 앞 24시간만 확정합니다.
- 판매 수입에서 ESS 처리량 기반 열화비를 뺀 값을 최대화합니다.
- ESS 출력·저장용량·효율·SOC 범위, 선로 판매 상한과 발전량을 함께 제약으로 반영합니다.
- 실행 종료 SOC를 다음 날 초기 SOC로 이월해 날짜 간 운영을 연속적으로 연결합니다.

### 4. 실행·모의 정산

- 전날 확정한 판매계획은 유지하고, 당일 실측 발전량에 맞춰 ESS 충·방전을 물리적으로 가능한 범위에서 재조정합니다.
- 전력수지, 출력 한도, SOC 범위·이월과 수입 구성을 매 실행마다 검산합니다.
- 수입을 다음 세 단계로 구분해 차이가 발생한 원인을 설명합니다.

| 수입 | 의미 |
| --- | --- |
| 예상 계획 수입 | 예측 발전량·예측 SMP로 계획할 때 예상한 수입 |
| 고정계획 사후 수입 | 계획을 바꾸지 않고 실측 발전량·실제 SMP를 적용한 수입 |
| 실행 수입 | 실측에 맞게 ESS 운전을 조정한 뒤 편차 정산까지 반영한 수입 |

`예상 계획 → 고정계획 사후`의 차이는 발전량·가격 예측오차의 영향이고, `고정계획 사후 → 실행`의 차이는 ESS 실행 조정 효과입니다.

### 5. 20년 경제성 및 참여 판단

- 2025년 모의 운영 수입을 기준연도 수입으로 사용합니다.
- 구축비, 정부지원율, 운영·유지비, 배터리 교체비, 비용 상승률과 할인율을 반영합니다.
- NPV, IRR, 단순·할인 회수기간, 손익분기 조건과 필요한 연간 추가 보상액을 계산합니다.
- ESS 용량정산금은 기준 참여 판단에서 제외하고, 제도상 인정될 경우의 별도 시나리오로 제공합니다.
- 결과는 `참여 검토` 또는 `경제성 재검토`로 제시하며, 손실 조건에는 필요한 보상 수준도 함께 보여줍니다.

## 대표 결과

### SPO+ 적용 전후 비교

동일한 설비·발전량 예측·정산 조건에서 SMP 예측 방식만 변경했습니다.

| 지표 | MAE 기준 학습 | SPO+ 수익 기준 학습 |
| --- | ---: | ---: |
| SMP MAE | 12.0원/kWh | 12.3원/kWh |
| 저녁–낮 가격 차 예측 | 5.5원/kWh | 12.4원/kWh |
| 2025년 연간 VPP 수입 | 1.84억 원 | 1.96억 원 |
| 20년 NPV | 9.01억 원 | <strong>10.30억 원</strong> |
| IRR / 할인 회수기간 | 24.9% / 4.7년 | <strong>27.1% / 4.3년</strong> |

실제 2025년 저녁–낮 가격 차는 평균 13.2원/kWh이며, SPO+는 이를 12.4원/kWh로 예측했습니다.

### 2025년 실행 조정 효과

SPO+ 대표 후보의 2025년 365일·8,760시간 결과입니다.

| 항목 | 결과 |
| --- | ---: |
| 예상 계획 수입 | 21,286.2만 원 |
| 발전량·가격 예측오차 영향 | −10,051.4만 원 |
| ESS 실행 조정 효과 | +8,372.3만 원 |
| 최종 실행 VPP 귀속 수입 | <strong>19,607.1만 원</strong> |
| 예측오차 손실 회복률 | <strong>83.3%</strong> |
| 충전 / 방전 | 1,080.7MWh / 975.2MWh |

### 같은 설비, 다른 구축비 가정

SPO+ 운영, ESS 2MW/8MWh, 판매 상한 2.5MW의 동일 조건입니다.

| 항목 | 국내 구축비 예시 | BNEF 2025 신품 가격 가정 |
| --- | ---: | ---: |
| 연간 VPP 귀속 수입 | 약 1.87억 원 | 약 1.96억 원 |
| 20년 NPV | <strong>−0.37억 원</strong> | <strong>+10.30억 원</strong> |
| 할인 투자비 회수 | 20년 내 불가 | 약 4.3년 |
| 필요한 연간 추가 보상 | 약 345.4만 원 | 필요 없음 |
| 판단 | 경제성 재검토 | 참여 검토 |

같은 출력과 저장용량이라도 배터리 구축비 가정에 따라 참여 판단이 달라집니다.

## 대시보드


JEJU FLOW는 다음 네 단계로 저장·검산된 결과를 보여줍니다.

1. **설비 검토:** 선로와 ESS 후보별 연간 수입, NPV, IRR, 회수기간 비교
2. **운영계획:** 발전량·SMP 예측과 판매·충전·방전·SOC 계획 확인
3. **운영 현황:** 계획과 실행 결과를 시간별 또는 기간별로 재생
4. **실적·정산:** 예상·고정계획 사후·실행 수입과 구성 항목 비교

FastAPI 조회 API는 다음 결과를 제공합니다.

| 엔드포인트 | 기능 |
| --- | --- |
| `GET /api/v1/dashboard/catalog` | 설비 후보와 경제성 지표 목록 |
| `GET /api/v1/dashboard/snapshot` | 선택 설비·날짜의 24시간 계획·실행·정산 결과 |
| `GET /api/v1/dashboard/period` | 지정 기간의 일별 운영·누적 수입 결과 |
| `GET /api/v1/dashboard/economics.pdf` | 선택 설비의 상세 경제성 PDF |

## 빠른 실행

### Docker Compose

Docker Desktop을 실행하고 아래 명령어를 실행합니다.

```bash
docker compose up --build
```

접속 주소: <http://localhost:8000/dashboard/>

이후 코드 변경 없이 다시 실행할 때는 다음 명령으로 충분합니다.

```bash
docker compose up
```

종료는 실행한 터미널에서 `Ctrl+C`를 누릅니다. 필요한 파일과 문제 해결 방법은 [React 대시보드 실행 안내](docs/react_dashboard.md)를 참고하세요.

### 로컬 개발 환경

Python 3.11 이상이 필요합니다.

```bash
python -m venv .venv
```

Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
python -m pip install -e ".[dev]"
pytest
python -m uvicorn api.main:app --reload
```

프런트엔드를 별도로 개발할 때는 `frontend/`에서 의존성을 설치한 뒤 Vite 개발 서버를 실행합니다. 공용 시연은 환경 차이를 줄이기 위해 Docker Compose 사용을 권장합니다.

## 기술 스택

| 영역 | 기술 |
| --- | --- |
| 데이터 처리 | Python, pandas, NumPy, PyArrow |
| 발전량·SMP 예측 | LightGBM, scikit-learn, SPO+ |
| ESS 최적화 | SciPy MILP·LP |
| API·보고서 | FastAPI, ReportLab |
| 프런트엔드 | React, TypeScript, Plotly |
| 실행 환경 | Docker Compose |
| 검증·협업 | pytest, GitHub Actions, Pull Request |

## 저장소 구조

저장소는 **분석 엔진 → 저장 결과 → 조회 API → 사용자 화면**의 흐름을 기준으로 구성했습니다. 계산 코드, 화면 코드, 설정, 테스트와 문서를 역할별로 분리하여 특정 기능의 구현과 검증 자료를 함께 찾을 수 있습니다.

```text
vpp-dispatch-agent/
├─ src/vpp/                       # Python 핵심 분석 엔진
│  ├─ generation_forecast/        # 태양광·풍력 48시간 예측
│  ├─ smp_forecast.py             # 제주 하루전 SMP 예측
│  ├─ spo_forecast.py             # 운영수익을 반영한 SPO+ 학습
│  ├─ optimization.py             # 48시간 Rolling MILP 운영계획
│  ├─ execution_rolling.py        # 실측 기반 ESS 실행 재조정
│  ├─ settlement.py               # 편차 정산과 VPP 귀속 수입 계산
│  ├─ distribution_backtest.py    # 2025년 365일 모의 운영
│  └─ project_economics.py        # 20년 NPV·IRR·회수기간 분석
│
├─ config/                        # 계산 조건과 시나리오
│  ├─ distribution_ess_v0.yaml    # 배전망 ESS·선로 조건
│  ├─ execution_v0.yaml           # 실행 재조정 조건
│  ├─ settlement_jeju_hourly.yaml # 제주 시간별 정산 조건
│  └─ project_economics_v0.yaml   # 구축비·지원율·수명 등 경제성 가정
│
├─ data/                          # 가공 데이터와 대시보드 재생 아카이브
├─ artifacts/                     # 학습 모델과 예측·평가 산출물
│
├─ api/                           # 저장 결과를 제공하는 FastAPI
│  ├─ main.py                     # API 진입점과 정적 대시보드 연결
│  ├─ dashboard.py                # 설비·일별·기간별 결과 조회
│  └─ economics_pdf.py            # 상세 경제성 PDF 생성
│
├─ dashboard/                     # 저장 결과 변환·검산·재생 보조 코드
├─ frontend/src/                  # React·TypeScript 사용자 화면
│  ├─ pages/                      # 설비 검토·운영계획·현황·정산 화면
│  ├─ components/                 # 공통 표·그래프·도움말 구성요소
│  └─ types.ts                    # API 응답 형식 정의
│
├─ tests/                         # 분석·정산·API의 단위·통합 테스트
├─ docs/                          # 설계 근거, 결과, 실행·인수인계 문서
├─ scripts/weather/               # NOAA GFS 수집과 품질검사 스크립트
├─ .github/workflows/ci.yml       # Pull Request·main 자동 테스트
│
├─ compose.yaml                   # API와 대시보드 공용 실행 구성
├─ Dockerfile                     # 프런트엔드 빌드와 Python 실행 환경
├─ pyproject.toml                 # Python 의존성·테스트 설정
└─ README.md                      # 프로젝트 전체 안내와 문서 진입점
```

### 폴더별 연결 관계

| 구분 | 시작 위치 | 다음 단계 |
| --- | --- | --- |
| 예측·운영 분석 | `src/vpp/` | 검산된 결과를 `data/`와 `artifacts/`에 저장 |
| 조건 변경 | `config/` | 분석 코드를 바꾸지 않고 ESS·선로·정산·경제성 시나리오 변경 |
| 결과 조회 | `api/` | 저장 결과를 JSON 또는 경제성 PDF로 제공 |
| 화면 표시 | `frontend/src/` | API 결과를 설비 검토·운영계획·현황·정산 화면으로 시각화 |
| 결과 검증 | `tests/` | 분석 제약, 수입 계산, API 응답과 PDF 생성을 자동 검사 |
| 근거 확인 | `docs/` | 데이터 계약, 수식, 실험 결과와 실행 방법 확인 |

전체 데이터 흐름은 다음과 같습니다.

```text
config/ + 입력자료
        ↓
src/vpp/ 분석 엔진
        ↓
data/ · artifacts/ 저장 및 검산
        ↓
api/ 조회 API
        ↓
frontend/src/ 사용자 대시보드
```

`dashboard/`는 Python으로 저장 결과를 생성·검산하고 재생 형식으로 변환하는 영역이며, `frontend/src/`는 사용자가 브라우저에서 확인하는 실제 화면입니다. 두 영역을 구분하여 분석용 처리와 사용자 화면의 책임이 섞이지 않도록 구성했습니다.

원본 발전량·기상·시장자료와 대용량 학습 모델은 팀 Drive에서 별도로 공유하며 `data/raw/`, `data/processed/`, `artifacts/`에 같은 구조로 배치합니다. API 키와 같은 비밀정보는 `.env`에 저장하고 커밋하지 않습니다.

## 테스트와 검증

분석 결과의 신뢰성을 확인하기 위해 데이터 입력부터 최적화, 실행·정산, 경제성 분석과 API까지 단계별 테스트를 구성했습니다.

| 검증 영역 | 주요 확인 내용 |
| --- | --- |
| 데이터·예측 입력 | 시간대·단위·결측·중복 및 계획일별 48시간 입력 검사 |
| ESS 최적화 | 전력수지, 충·방전 출력 한도, SOC 범위와 종료 SOC 검사 |
| 날짜 간 연속성 | 전날 실행 종료 SOC가 다음 날 초기 SOC로 이어지는지 검사 |
| 실행·정산 | 판매계획 고정, 편차 정산, 예상·사후·실행 수입 구성 검사 |
| 연간 운영 | 365일 Rolling 운영과 저장 아카이브 일관성 검사 |
| 경제성 분석 | 20년 현금흐름, NPV·IRR·회수기간 및 손익분기 계산 검사 |
| API·대시보드 | 설비 목록, 일별·기간별 결과와 PDF 응답 검사 |

Pull Request와 `main` 브랜치 반영 시 GitHub Actions에서 다음 명령을 자동으로 실행합니다.

```bash
pytest
```

관련 테스트는 [`tests/`](tests/)에서 확인할 수 있으며, CI 설정은 [`.github/workflows/ci.yml`](.github/workflows/ci.yml)에 기록되어 있습니다.


## 상세 문서

| 주제 | 문서 |
| --- | --- |
| 데이터 계약 | [docs/data_contract.md](docs/data_contract.md) |
| 발전량 예측 설계 | [docs/generation_forecast_design(11-03).md](<docs/generation_forecast_design(11-03).md>) |
| 발전량 예측 결과 | [docs/generation_forecast_results.md](docs/generation_forecast_results.md) |
| SMP 예측 | [docs/smp_forecast.md](docs/smp_forecast.md) |
| SPO+ 실험 결과 | [docs/results/spo_forecast_20261117.md](docs/results/spo_forecast_20261117.md) |
| ESS 수식·제약 | [docs/formulation.md](docs/formulation.md) |
| 실행·정산 | [docs/execution_settlement.md](docs/execution_settlement.md) |
| 20년 경제성 분석 | [docs/project_economics.md](docs/project_economics.md) |
| React 대시보드 | [docs/react_dashboard.md](docs/react_dashboard.md) |
| 운영자 대시보드 | [docs/operator_dashboard.md](docs/operator_dashboard.md) |
| 데이터 인수인계 검증 | [docs/data_handoff_audit.md](docs/data_handoff_audit.md) |

## 데이터 범위와 한계

- 발전량 모델은 제주 전체가 아니라 태양광 18개소와 풍력 3개 단지로 구성한 표본 포트폴리오를 예측합니다.
- 배전망 ESS 운영 시뮬레이션은 공고의 접속 대기 태양광 5.7MW 연계 조건에 맞춰 태양광만 사용합니다.
- 실제 한전의 선로별 시간가변 허용범위가 공개되지 않아 08~18시 고정 판매 상한과 발전량 기반 시간가변 상한 시나리오를 사용합니다.
- 대표 결과는 지원율 50%, 운영기간 20년, 할인율 7%를 가정합니다.
- 20년 경제성은 2025년 모의 운영 수입을 기준연도 수입으로 사용하며 실제 장기 시장가격을 예측한 결과가 아닙니다.
- REC와 용량정산금은 공개자료에 근거한 분석 시나리오이며 실제 계약·정산 조건과 다를 수 있습니다.
- 출력제어 완화와 현장 운영 효과는 실제 설비·선로자료를 확보한 뒤 추가 검증해야 합니다.

## 팀

서강대학교 캡스톤디자인 **A+팀**

- 김규리 · 김리나 · 박시영 · 오유준 · 이재원
- 지도교수: 장두성
- 멘토: 박순영

## 참고 연구

- Elmachtoub, A. N., & Grigas, P. (2022). *Smart “Predict, then Optimize”*. Management Science, 68(1), 9–26. <https://doi.org/10.1287/mnsc.2020.3922>
- Zheng et al. (2026). *Smart predict-then-optimize-based model predictive control for Virtual Power Plants with battery storage*. Journal of Energy Storage. <https://doi.org/10.1016/j.est.2025.119606>
