# 한국형 다계좌 ETF 은퇴 복리 시뮬레이터 — 설계 문서

- 작성일: 2026-12-13
- 위치: `retirement-sim/` (기존 Streamlit `stock.py`와 독립, 기존 파일 수정 없음)
- 상태: 사용자 위임(“남은 결정은 세션 판단에 맡김”)에 따라 승인된 것으로 진행

## 1. 의도와 목적

개인 투자자가 일반(국내/해외직투)·중개형 ISA·연금저축·DC/IRP에 ETF를 배치했을 때,
과세이연·비과세·세액공제 환급 재투자·배당 재투자·DC 70% 규제가 **은퇴 시점 실질 세후 자산**과
**은퇴 후 지속 가능한 인출액**을 얼마나 바꾸는지 숫자로 보여주는 개인용 도구.
핵심 질문: “절세 계좌를 쓰면 세금이 얼마나 줄어드나(Tax-Alpha), 몇 살까지 버티나.”

### 목표
- 순수 TS 엔진(`src/engine/`)이 월 단위로 적립·분배·과세·리밸런싱·인출을 시뮬레이션, 단위 테스트로 검증.
- ETF 프리셋은 JSON 데이터(사용자 추가/편집 가능), 규제 상수는 설정 파일(asOf 포함).
- 3중 비교(①절세+재투자 ②전액 일반 ③배당 미재투자), Tax-Alpha, 인출 시뮬레이터, 규제 시나리오 비교.
- LocalStorage 자동 저장, JSON Export/Import.

### 비목표 (명시적 범위 밖)
- 금융소득종합과세(연 2,000만 원 초과) 정밀 계산 → 초과 연도 **경고만** 표시.
- 건강보험료, 상속·증여, 국민연금 등 공적연금 계산(공적연금은 “기타 월 소득” 입력값으로만 반영).
- 시세 변동성/몬테카를로(첫 버전은 결정론적 기대수익률).
- 사적연금 1,500만 원 초과 시 종합과세 선택 → **16.5% 분리과세로 고정**.
- 퇴직소득세 정식 계산(근속연수공제·환산급여) → 사용자 입력 **실효세율** 방식(결정 (b)).
- 생산적금융 ISA(2026 신설) 등 신규 ISA 유형.
- 서버, 로그인, 실시간 시세.

### 반목표 (기술적으로 돌아가도 실패인 것)
- 확인 안 된 세율·한도를 사실처럼 표시하는 것 → 모든 규칙 상수는 `asOf`·`source`·`verified`를 가진다.
- UI에 세금 로직이 새는 것 → UI는 엔진 결과만 렌더링.
- 금액 계산 오차 누적으로 테스트가 “대충 맞음”이 되는 것 → 손계산 가능한 시나리오로 정확값 검증.

## 2. 검증된 규정 (기준일 2026-12-13, 웹 검색으로 확인)

| 항목 | 값 | 판정 | 근거 |
|---|---|---|---|
| 적격 TDF | 위험자산 70% 한도 면제, 100% 편입 가능 → `tdfAsSafe` 기본 **true** | 사실 | 금감원 보도자료 2026.3.31(시행세칙 개정, 4.1 시행: 적립기 안전자산 20%↑, 특정국 80% 상한) [kiri.or.kr PDF], NH-Amundi 안내 |
| 채권혼합형 안전자산 경계 | 주식 비중 **50% 이하**(2023 개정으로 40→50%) → `equityRatio <= SAFE_MIX_EQUITY_CAP` | 사실 | 퇴직연금감독규정 개정 보도, 운용사 안내 |
| TDF ETF 적격 제외 검토 | 과거 보도, 결론 미확인 | 확인 필요 | wealthm.co.kr |
| ISA 한도 | 연 2,000만/총 1억, 비과세 200만(서민형 400만). 4,000만·500만 확대안은 **국회 무산** | 사실(복수 출처) | issuebrief, 시사저널e 등. 금융위 원문 미확인 → 설정값 |
| ISA 초과분 | 9.9% 분리과세 | 사실 | |
| ISA→연금 전환 | 전환액 10%, 최대 300만 추가 세액공제 대상 | 사실 | |
| 연금저축 세액공제 | 연 600만(연금저축), IRP 합산 900만, 총급여 5,500만 이하 16.5% / 초과 13.2% | 사실 | |
| 연금계좌 납입한도 | 연금저축+IRP 연 1,800만(ISA 전환액 별도) | 사실 | |
| 연금소득세(확정형) | 55~69세 5.5%, 70~79세 4.4%, 80세+ 3.3% | 사실 | 국세청·운용사 안내 |
| 연금소득세(종신형) | **3.3%**(4%→3%, 2025.12.2 국회 의결, 2026.1.1 이후 수령분) | 사실 | 기재부 카드뉴스, NTN 2025 개정세법 총정리, 뉴스1 |
| 사적연금 1,500만 초과 | 그해 해당 소득 **전액** 16.5% 분리과세(또는 종합과세 선택) | 사실 | |
| 이연퇴직소득 연금수령 | 퇴직소득세의 70%(1~10년차) / 60%(11~20년차) / **50%(21년차~, 2026 시행)** | 사실 | 2025 개정세법 |
| 국내상장 해외·채권 ETF 일반계좌 매매차익 | 배당소득 15.4%, 250만 공제 없음 | 사실 | KB자산운용 2026.6 |
| 해외직투 | 분배 15% 원천, 양도차익 연 250만 공제 후 22% | 사실 | |
| 퇴직연금 위험자산 한도 | 현행 70%. 2026.10 정부 “IRP 단계적 완화” 발표, 법령 미확정 | 미확정 → 규제 시나리오 | fnnews 2026.10.29, wowtv |

> 앞선 대화에서 “종신형 4.4%”라고 한 것은 **틀렸음**(2026년부터 3.3%). 사용자 원 명세가 맞다.

출처 URL은 `src/config/taxRules.ts`의 각 상수 `source`에 기록한다.

## 3. 접근법 (결정: A)

| | 내용 | 장점 | 단점 |
|---|---|---|---|
| **A (채택)** | Vite + React + TS + Tailwind + Recharts + Vitest, 단일 앱, 엔진 `src/engine/` 순수 함수 | 가장 단순, 테스트 빠름, 정적 배포 | 엔진 분리를 lint 규칙으로만 강제 |
| B | Next.js | 추후 서버 기능 확장 쉬움 | SSR/서버 불필요, 복잡도만 증가 |
| C | pnpm 워크스페이스(engine/web) | 패키지 경계로 분리 강제 | 설정 비용, 재사용 계획 없음 |

선택 이유: 서버가 필요 없는 계산기이고, 엔진 분리는 `eslint no-restricted-imports`(engine에서 react/DOM import 금지)로 충분.

부가 결정(빌더 재량 아님, 확정):
- 상태: `zustand` + 수동 LocalStorage 영속(디바운스 500ms), 스키마 버전 필드.
- 입력 검증/Import: `zod` 스키마.
- 계산 단위: **월 단위 스텝**, 연 단위 이벤트(세액공제 환급, ISA 만기, 강제 리밸런싱, 해외 양도세 정산, 연금 인출 계획).
- 금액: `number`(원 단위 부동소수), 표시 시 반올림. 테스트는 `toBeCloseTo`(소수 2자리 이상).

## 4. 도메인 모델

### 4.1 ETF 프리셋 (`src/data/etfPresets.json`)
```ts
type Etf = {
  id: string; name: string; ticker: string; listing: 'KR'|'US';
  category: '국내주식'|'국내상장해외주식'|'커버드콜'|'채권혼합'|'채권'|'금리형'|'TDF'|'해외직투';
  pensionClass: 'risky'|'safe'|'excluded';
  equityRatio: number;          // 0~1 실제 주식 편입 비중
  taxableGainRatio: number;     // 0~1 일반계좌/ISA에서 매매차익 중 배당소득 과세 대상 비율 (국내주식형 0, 해외·채권 1, 혼합은 채권분)
  allowedAccounts: AccountKind[];
  isTR: boolean; distributionFreq: 'none'|'monthly'|'quarterly'|'semiannual'|'annual';
  taxFreeRatio: number;         // 분배금 중 비과세 비율(국내 옵션 프리미엄)
  expectedReturn: number;       // 기초자산 연 기대 총수익률(배당 포함, 보수 차감 전) — 가정
  expectedYield: number;        // 연 분배율 — 가정/추정
  totalFee: number;             // 연 총보수
  isLeveraged: boolean; derivativeRiskOver40: boolean; isTDF: boolean;
  asOf: string; verified: boolean; sources: string[]; notes?: string;
}
```
- `taxableGainRatio`는 원 명세에 없던 필드. 국내상장 해외주식형/채권형의 일반계좌 매매차익 15.4% 과세(2절)를 반영하기 위해 추가.
- 사용자 편집 프리셋은 시나리오(LocalStorage)에 `customEtfs`/`etfOverrides`로 저장, 원본 JSON은 불변.
- 수익 분해(월 복리): 비TR 가격성장률 `g = expectedReturn − totalFee − expectedYield`, TR은 `g = expectedReturn − totalFee`(분배 내부 재투자).

### 4.2 계좌
`AccountKind = 'taxable_kr'|'taxable_us'|'isa'|'pension_savings'|'dc_irp'` (DC와 IRP는 같은 규칙, `subtype: 'DC'|'IRP'`로 구분; DB형은 미지원).

```ts
type Account = {
  id; kind; label; subtype?: 'DC'|'IRP'; isaType?: 'general'|'seomin';
  initialBalance: number; initialCostBasis?: number;
  monthlyContribution: number;          // 개인 납입
  holdings: { etfId: string; weight: number }[];  // 목표 비중 합 1
  // DC 전용
  employerContributionRate?: number;    // 기본 1/12 (연봉 대비), 월할 입금
  // ISA 전용
  isaCycleYears?: number;               // 기본 3
  isaMaturityAction?: 'toPension'|'toTaxable';
  isaMaturityTargetId?: string;
}
```

### 4.3 시나리오
- 프로필: 현재 나이, 은퇴 나이, 연금 개시 나이(≥55), 시뮬레이션 종료 나이(기본 95), 총급여·급여상승률, 물가상승률, 실질/명목 표시 토글, 연 적립 증액률, 기타 월 소득(공적연금 등, 실질).
- 옵션: `reinvestDistributions`, `reinvestTaxRefund` + `refundTargetAccountId`, `harvestUsGainsAnnually`(250만 공제 활용 매년 차익 실현·재매수), `lifeAnnuity`(종신형 세율), `retirementIncomeTaxRate`(이연퇴직소득 실효세율, 기본 0.05 — 가정), 인출 목표(실질 월 금액) 또는 “최대 지속 가능액 계산”.
- 규제 시나리오(`src/config/regulation.ts`): `RISK_CAP`(0.7), `SAFE_MIX_EQUITY_CAP`(0.5), `tdfAsSafe`(true), `overLimitPolicy`('blockNewBuys'|'forceRebalance'), `asOf`. 프리셋: “현행(2026-12)”, “IRP 완화(가정: 1.0)” 등.

## 5. 엔진 규칙

### 5.1 편입·위험비중 (`src/engine/accountRules.ts`)
- 편입 가능: `etf.allowedAccounts`를 기본으로 하되 계좌 규칙이 우선:
  - DC/IRP: US 상장, 레버리지/인버스, 파생위험평가액 40% 초과 불가. `excluded` 불가.
  - 연금저축: US 상장, 레버리지/인버스 불가.
  - ISA: US 상장 불가.
  - taxable_kr: KR 상장만. taxable_us: US 상장만(원 명세의 “일반 해외직투 계좌”).
- `effectiveClass(etf, reg)`: 채권/금리형 → safe; 채권혼합 → `equityRatio <= SAFE_MIX_EQUITY_CAP ? safe : risky(+경고)`; TDF → `tdfAsSafe ? safe : risky`; 그 외 프리셋값. 금(현물)은 risky.
- `validateAllocation(account)`: DC/IRP에서 risky 합 > RISK_CAP이면 **거부** + safe 대체안(같은 계좌 내 risky 비중을 비례 축소하고 차액을 safe 후보(보유 safe 비례, 없으면 `kodex-cd-rate` 같은 기본 safe)로 이동한 제안 배열) 반환.
- 노출 지표: 규제 비중(Σ risky weight)과 실질 주식 노출(Σ weight×equityRatio)을 계좌별로 반환.
- 운용 중 초과: `blockNewBuys` → 해당 월 신규 적립금(회사 부담금 포함)은 safe 보유분에만 목표 비중 비례로 배분(초과 해소 시 원래 비중). `forceRebalance` → 매년 12월 risky가 cap 초과면 cap까지 safe로 이동(과세 없음).

### 5.2 월 스텝 순서 (적립기)
1. 적립 입금(개인·DC 회사 부담금·환급금 재투자) → 목표 비중(또는 규제 정책) 배분, 연금계좌 납입 기록.
2. 가격 성장(월 복리, 위 `g`).
3. 분배(비TR, 주기 월에 `value × yield/횟수`): 세금 = 분배 × (1 − taxFreeRatio) × 세율.
   - taxable_kr 15.4%, taxable_us 15%, ISA/연금 0%(ISA는 과세 대상 소득으로 누적 기록).
   - 재투자 ON → 세후액 동일 보유분 매수(원가 증가), OFF → 계좌 현금(무수익)으로 적립.
4. 연말(12월): 세액공제 계산, 강제 리밸런싱, 해외 양도세 수확(옵션), ISA 만기 처리, 금융소득 2,000만 경고 점검.
5. 이듬해 2월: 세액공제 환급금 입금(옵션 ON, 대상 계좌의 해당 연도 한도 내).

### 5.3 과세 상세
- **taxable_kr 매도 시**: 보유분별 `deferredTaxable` 누적 = 가격상승분 × taxableGainRatio (+ TR이면 내부 재투자된 분배분 × (1−taxFreeRatio)). 매도 비율만큼 15.4% 과세(음수면 0).
- **taxable_us**: 원가 추적, 매도 시 실현 차익을 연도별 합산, 연 250만 공제 후 22%. `harvestUsGainsAnnually`면 매년 12월 미실현 이익 중 250만까지 실현(세금 0, 원가 상향).
- **ISA**: 운용 중 세금 0. 과세 대상 소득 = 분배 × (1−taxFreeRatio) + 가격상승 × taxableGainRatio (손익통산: 손실이면 차감). 만기 시 (소득 − 비과세 한도)+ × 9.9%. 만기 처리: `toPension`이면 세후액을 연금저축(또는 지정 연금계좌)에 이전, 전환액 10%(최대 300만) 세액공제(다음 해 환급), 이전액은 1,800만 한도 제외; `toTaxable`이면 지정 일반계좌로 이전. 그 후 새 ISA 사이클 시작(월 적립 계속). 은퇴 시점에 진행 중인 ISA도 정산·이전한다.
- **연금계좌 세액공제**: 연금저축 개인 납입 min(·, 600만) + IRP/DC 개인 추가납입 → 합산 min(·, 900만) × 세율(총급여 ≤5,500만 16.5%, 초과 13.2%) + ISA 전환 공제. 연금계좌 개인 납입 합이 1,800만 초과면 입력 단계에서 경고, 초과분은 납입 안 함(clamp).
- **연금계좌 원천 3분할 버킷**: ① 과세제외(세액공제 안 받은 원금) ② 이연퇴직소득(DC 초기잔액·회사 부담금) ③ 그 외(공제받은 원금+운용수익) = 잔액 − ①− ②. 인출은 법정 순서 ①→②→③.
  - ② 세율 = `retirementIncomeTaxRate` × (수령연차 ≤10: 0.7, ≤20: 0.6, 이후 0.5).
  - ③ 세율: 그해 ③ 합계 ≤1,500만이면 나이별(5.5/4.4/3.3%, 종신형 옵션 3.3%), 초과면 그해 ③ 전액 16.5%.
  - 연금수령한도: 연 수령액 ≤ 연초평가액 / (11 − 수령연차) × 1.2 (11년차 이후 무제한). 초과분은 연금외수령: ③에 대해 16.5%, ②는 퇴직소득세 100%.
  - DC는 은퇴 시 IRP로 이전된 것으로 간주(같은 계좌 계속).

### 5.4 인출기 (`src/engine/withdrawal.ts`)
- 은퇴 나이부터 매년 1월 연간 필요액(목표 실질 월액 × 12 × 물가지수 − 기타소득)을 **세후 기준**으로 마련, 이후 12개월 성장.
- 그리디 순서(가이드이자 엔진 전략):
  1. (연금 개시 후) 연금 ① → ② (한도 내)
  2. 연금 ③ — 그해 ③ 누계 1,500만까지 (한도 내)
  3. taxable_us — `harvest`와 무관하게 실현 차익 250만까지 우선
  4. taxable_kr → taxable_us 나머지
  5. 연금 ③ 1,500만 초과(16.5%) → 한도 초과 연금외수령
- 세후 필요액을 맞추기 위해 각 원천에서 gross-up(세율 고정 구간이므로 닫힌식/반복 3회 수렴).
- 출력: 연도별 원천별 인출액·세금 테이블, 고갈 나이(필요액 미충족 첫 해), 최대 지속 가능 실질 월액(종료 나이까지 고갈 없음, 이분탐색 1만 원 정밀도).

### 5.5 비교 시나리오
- ① 기준: 설정 그대로.
- ② 전액 일반: 모든 계좌를 `taxable_kr`로 변환(같은 ETF; US 상장은 taxable_us 유지), DC 회사 부담금도 같은 금액을 일반계좌 적립으로 간주, 세액공제 없음, ISA 없음. (단순화: 회사 부담금을 현금 수령 시 과세는 무시 — UI 각주)
- ③ 배당 미재투자: ①과 동일, `reinvestDistributions=false`.
- 지표 “은퇴 시점 세후 실질 자산” = Σ(계좌별 즉시 청산 가정 세후액) ÷ 물가지수. 연금계좌는 버킷별 연금 개시 첫해 세율로 환산(①0, ②실효×0.7, ③나이별 세율)한 **연금수령 기준 세후 평가액**.
- **Tax-Alpha** = (②의 누적 납부세액 + 청산세) − (①의 누적 납부세액 + 청산세) + ①의 누적 세액공제 환급액. 명목/실질 둘 다 제공.

### 5.6 엔진 공개 API
```ts
simulate(scenario, presets, regulation): SimulationResult   // 월별 시계열 + 연도별 요약 + 경고
compareScenarios(...): { base, allTaxable, noReinvest, taxAlpha }
solveMaxWithdrawal(...): number
validateScenario(...): ValidationIssue[]   // 편입 불가, 70% 초과, 납입 한도 초과 등
```
결정론적·순수(난수/Date.now 금지). 시작 연·월은 시나리오의 `startDate` 입력으로 받는다(기본 2027-01).

## 6. UI

단일 페이지, 상단 탭 5개. 레이아웃은 데스크톱 우선, 모바일은 1열.
```
[시뮬레이터] [계좌·포트폴리오] [인출 계획] [ETF 프리셋] [규제 시나리오]   (저장됨 ✓ | Export | Import)
┌ KPI: 은퇴 시 세후 실질자산 | Tax-Alpha | 월 인출 가능액(실질) | 자산 고갈 나이 ┐
│ 3중 비교 라인차트 (나이 축, 실질/명목 토글)                                     │
│ 계좌별 누적 영역차트                                                           │
└ 경고 목록 (70% 초과, 납입 한도, 금융소득 2,000만 초과 연도, 미검증 프리셋 사용) ┘
```
- 계좌·포트폴리오: 계좌 카드(종류·월 적립·초기잔액·보유 ETF 비중 편집), DC/IRP 카드에 “규제 위험비중 vs 실질 주식노출” 바, 70% 초과 시 저장 거부 + 대체안 버튼.
- 인출 계획: 목표 월액 입력/최대 지속액 버튼, 연도별 원천·세금 표, 순서 가이드 설명.
- ETF 프리셋: 표(검색·필터), 행 편집/추가/복원, `verified:false`는 배지.
- 규제 시나리오: 2~3개 규제 설정을 나란히 돌려 결과 KPI 비교.
- 차트 규칙은 `dataviz` 스킬 기준(일관된 팔레트, 범례, 툴팁, 다크/라이트 대비).
- 숫자 표기: 억/만 원 단위 축약(예: 12.3억), 툴팁은 원 단위.

## 7. 테스트 전략
- 엔진: Vitest 단위 테스트를 먼저 작성(TDD). 손계산 가능한 최소 시나리오(1계좌·1ETF·1~3년)로 정확값 검증 + 경계값(1,500만 정확히, 250만 공제, 비과세 한도, 혼합 주식비중 0.5 정확히, 70% 정확히).
- 스키마: zod round-trip(Export→Import 동일성).
- UI: 컴포넌트 스모크 테스트(@testing-library/react) 최소 + Playwright 스크린샷으로 수동 확인.
- 빌드: `tsc --noEmit`, `eslint`, `vitest run`, `vite build` 모두 통과가 완료 조건.

## 8. 빌더 재량
- 컴포넌트 분해, 스타일 세부, 차트 색(데이터비즈 팔레트 내), 파일 내부 구조.
- 기본 시나리오 예시 값(30세·은퇴 60세·연봉 5,000만 등 합리적 기본값).

## 9. 사용자 확인이 필요한 항목(구현은 가정값으로 진행)
- `retirementIncomeTaxRate` 기본 5%는 가정. 본인 예상 퇴직소득세 실효세율 입력 권장.
- ETF `expectedReturn`/`expectedYield`는 가정, 총보수 등은 검색 기반(미검증은 표시).
