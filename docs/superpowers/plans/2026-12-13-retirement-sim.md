# 한국형 다계좌 ETF 은퇴 복리 시뮬레이터 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 다계좌(일반 국내/해외직투·ISA·연금저축·DC/IRP) ETF 적립·재투자·과세·인출을 월 단위로 시뮬레이션하는 정적 웹앱.

**Architecture:** `retirement-sim/` 아래 Vite SPA. `src/engine/`은 React·DOM·Date.now·Math.random을 쓰지 않는 순수 TS(ESLint로 강제). UI는 zustand 스토어의 시나리오를 엔진에 넣고 결과만 렌더링. 규칙 상수는 `src/config/`, ETF 프리셋은 `src/data/etfPresets.json`.

**Tech Stack:** Node 22, Vite 8, React 19, TypeScript 5 (strict), Tailwind CSS 4 (`@tailwindcss/vite`), Recharts 3, zod 4, zustand 5, Vitest 4 + @testing-library/react + jsdom, ESLint 9 (flat config, typescript-eslint).

**Spec:** `docs/superpowers/specs/2026-12-13-retirement-sim-design.md` (2절 규정표, 5절 엔진 규칙, 7-1절 확정 사항이 이 계획의 근거)

## Global Constraints

- 모든 경로는 `retirement-sim/` 기준. 저장소 루트의 `stock.py`, `requirements.txt`, `.devcontainer/` 수정 금지.
- 엔진 파일(`src/engine/**`, `src/config/**`)은 `react`, `react-dom`, `zustand`, `recharts` import 금지, `Date.now`/`new Date()`/`Math.random` 금지.
- 금액 단위 원(number). 비율은 0~1 소수. 연 → 월 환산은 `(1+g)^(1/12) − 1`.
- 세율·한도 상수는 `src/config/taxRules.ts`에만 둔다. 각 상수는 `{ value, asOf: '2026-12-13', source: string, verified: boolean }`.
- 값: 일반 국내 원천 0.154, 해외직투 분배 원천 0.15, 해외 양도 공제 2,500,000 / 세율 0.22, ISA 비과세 일반 2,000,000 / 서민형 4,000,000, ISA 초과 0.099, ISA 연 납입 20,000,000, 연금저축 공제한도 6,000,000, 연금계좌 합산 공제한도 9,000,000, 연금계좌 납입한도 18,000,000, ISA 전환 추가공제 0.1 / 최대 3,000,000, 공제율 총급여 ≤55,000,000 → 0.165 / 초과 0.132, 연금소득세 <70세 0.055 / <80세 0.044 / 80세+ 0.033 / 종신형 0.033, 사적연금 분리과세 기준 15,000,000 / 초과 0.165, 이연퇴직소득 감면 1~10년차 0.7 / 11~20년차 0.6 / 21년차~ 0.5, 연금외수령 기타소득 0.165, 금융소득종합과세 경고 기준 20,000,000.
- 규제 기본값(`src/config/regulation.ts`): `riskCap 0.7`, `safeMixEquityCap 0.5`(경계 포함 `<=`), `tdfAsSafe true`, `overLimitPolicy 'blockNewBuys'`, `asOf '2026-12-13'`. 프리셋 2개: `current-2026-12`(confirmed true), `irp-relaxed-hypothetical`(riskCap 1.0, confirmed false, note “2026.10 정부 IRP 단계적 완화 발표, 법령 미확정”).
- 기본 안전자산 ETF id: `kodex-cd-rate-active`.
- UI 문구는 한국어. 금액 표기 `formatKrw`: ≥1억 → `12.3억`, ≥1만 → `1,234만`, 미만 → `9,999원`.
- 커밋 메시지 끝에 다음 두 줄:
  `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>` / `Claude-Session: https://claude.ai/code/session_01SixH9Qm1aGSC3BCMuzqezA`
- 테스트 명령: `cd retirement-sim && npx vitest run <path>`.

## Review Focus

1. 연금계좌 잔액이 버킷 원금 합(b1+b2)보다 작아진 경우(손실) → 버킷 비례 축소, 음수 버킷 없음. (Task 6 테스트)
2. 비중 합이 1이 아닌 보유 목록·빈 보유 목록 계좌 → 검증 경고, 적립금은 현금으로 남고 예외 없음. (Task 3, Task 4 테스트)
3. 은퇴 나이 ≤ 현재 나이, 연금 개시 < 55, 종료 나이 ≤ 은퇴 나이 → `validateScenario`가 오류 반환, `simulate`는 throw 하지 않고 빈 결과+오류. (Task 7 테스트)
4. 참조 ETF id가 프리셋에 없음(사용자가 프리셋 삭제 후 Import) → 해당 보유분 무시 + 경고 `UNKNOWN_ETF`. (Task 7 테스트)
5. Import JSON이 구버전/손상 → zod 오류 메시지 표시, 기존 상태 유지. (Task 9 테스트)

---

### Task 1: 프로젝트 스캐폴드 + 타입 + 설정 상수 + zod 스키마

**Files:**
- Create: `retirement-sim/{package.json,vite.config.ts,tsconfig.json,tsconfig.node.json,eslint.config.js,index.html,.gitignore}`, `retirement-sim/src/{main.tsx,App.tsx,index.css}`
- Create: `src/engine/types.ts`, `src/engine/schema.ts`, `src/config/taxRules.ts`, `src/config/regulation.ts`
- Test: `src/engine/__tests__/schema.test.ts`, `src/config/__tests__/config.test.ts`

**Interfaces — Produces (`src/engine/types.ts`):**
```ts
export type AccountKind = 'taxable_kr'|'taxable_us'|'isa'|'pension_savings'|'dc_irp';
export type PensionClass = 'risky'|'safe'|'excluded';
export type DistributionFreq = 'none'|'monthly'|'quarterly'|'semiannual'|'annual';
export type EtfCategory = '국내주식'|'국내상장해외주식'|'커버드콜'|'채권혼합'|'채권'|'금리형'|'TDF'|'해외직투';
export interface Etf { id:string; name:string; ticker:string; listing:'KR'|'US'; category:EtfCategory;
  pensionClass:PensionClass; equityRatio:number; taxableGainRatio:number; allowedAccounts:AccountKind[];
  isTR:boolean; distributionFreq:DistributionFreq; taxFreeRatio:number; expectedReturn:number;
  expectedYield:number; totalFee:number; isLeveraged:boolean; derivativeRiskOver40:boolean; isTDF:boolean;
  asOf:string; verified:boolean; sources:string[]; notes?:string }
export interface HoldingTarget { etfId:string; weight:number }
export interface Account { id:string; kind:AccountKind; label:string; subtype?:'DC'|'IRP'; isaType?:'general'|'seomin';
  initialBalance:number; initialCostBasis?:number; monthlyContribution:number; holdings:HoldingTarget[];
  employerContributionRate?:number;            // DC: 연봉 대비, 기본 1/12
  isaCycleYears?:number; isaMaturityAction?:'toPension'|'toTaxable'; isaMaturityTargetId?:string;
  isaElapsedMonths?:number; initialIsaTaxableIncome?:number;
  initialBucket1?:number; initialBucket2?:number; pensionYearOffset?:number }
export interface Profile { currentAge:number; retirementAge:number; pensionStartAge:number; endAge:number;
  annualSalary:number; salaryGrowth:number; inflation:number; contributionGrowth:number;
  otherMonthlyIncomeReal:number; startYear:number; startMonth:number }
export interface Options { reinvestDistributions:boolean; reinvestTaxRefund:boolean; refundTargetAccountId?:string;
  harvestUsGainsAnnually:boolean; lifeAnnuity:boolean; retirementIncomeTaxRate:number;
  targetMonthlyWithdrawalReal:number; showReal:boolean }
export interface RegulationConfig { id:string; label:string; riskCap:number; safeMixEquityCap:number;
  tdfAsSafe:boolean; overLimitPolicy:'blockNewBuys'|'forceRebalance'; asOf:string; confirmed:boolean; note:string }
export interface Scenario { schemaVersion:1; profile:Profile; accounts:Account[]; options:Options;
  regulationId:string; customRegulations:RegulationConfig[]; customEtfs:Etf[]; etfOverrides:Record<string, Partial<Etf>> }
export interface Warning { code:string; message:string; accountId?:string; year?:number }
export type WithdrawalTier = 'cash'|'bucket1'|'bucket2'|'bucket3'|'bucket3Excess'|'overLimit'|'taxable_kr'|'taxable_us';
export interface WithdrawalSource { accountId:string; tier:WithdrawalTier; gross:number; tax:number }
export interface WithdrawalRow { year:number; age:number; needNet:number; sources:WithdrawalSource[]; shortfall:number }
export interface YearSummary { year:number; age:number; contributions:number; employerContributions:number;
  distributionsGross:number; taxesPaid:number; taxCreditRefund:number; withdrawalsNet:number;
  endValue:number; afterTaxValue:number; afterTaxValueReal:number; byAccount:Record<string,number> }
export interface SimulationResult { years:YearSummary[]; withdrawals:WithdrawalRow[];
  atRetirement:{ value:number; afterTax:number; afterTaxReal:number; cumulativeTax:number; liquidationTax:number; cumulativeRefund:number };
  lifetime:{ totalTax:number; totalRefund:number; endAfterTax:number; endLiquidationTax:number };
  depletionAge:number|null; warnings:Warning[]; errors:Warning[] }
```
`schema.ts`: zod 스키마 `EtfSchema`, `ScenarioSchema`(위 타입과 1:1, `z.infer` 타입이 위 인터페이스에 할당 가능해야 함), `parseScenario(json: unknown): { ok:true; scenario:Scenario } | { ok:false; error:string }`.
`taxRules.ts`: `export const TAX = { ... }` (Global Constraints 값, 키 이름은 camelCase, 예 `TAX.krWithholding.value === 0.154`).
`regulation.ts`: `export const REGULATION_PRESETS: RegulationConfig[]`, `getRegulation(id: string, custom: RegulationConfig[]): RegulationConfig`(없으면 `current-2026-12`).

- [ ] **Step 1:** Vite React-TS 스캐폴드, 의존성 설치(`react react-dom recharts zod zustand`, dev: `vitest @testing-library/react @testing-library/jest-dom jsdom tailwindcss @tailwindcss/vite eslint typescript-eslint @vitejs/plugin-react`). `package.json` scripts: `dev`, `build`(`tsc -b && vite build`), `test`(`vitest run`), `lint`(`eslint .`), `typecheck`(`tsc -b --noEmit` 또는 동등). Vitest environment: engine은 node, UI 테스트는 파일 상단 `// @vitest-environment jsdom`.
- [ ] **Step 2:** ESLint flat config에 `src/engine/**`, `src/config/**` 대상 `no-restricted-imports`(react, react-dom, zustand, recharts)와 `no-restricted-syntax`(`Date.now`, `new Date`, `Math.random`) 규칙.
- [ ] **Step 3: 실패 테스트 작성**
```ts
// config.test.ts
expect(TAX.krWithholding.value).toBe(0.154);
expect(TAX.pensionSeparateThreshold.value).toBe(15_000_000);
for (const c of Object.values(TAX)) { expect(c.asOf).toBe('2026-12-13'); expect(c.source.length).toBeGreaterThan(0); }
expect(getRegulation('nope', []).id).toBe('current-2026-12');
expect(getRegulation('irp-relaxed-hypothetical', []).riskCap).toBe(1.0);
// schema.test.ts
const s = makeScenario(); // 테스트 내 최소 시나리오 팩토리
expect(parseScenario(JSON.parse(JSON.stringify(s)))).toEqual({ ok: true, scenario: s });
expect(parseScenario({ schemaVersion: 2 }).ok).toBe(false);
expect(parseScenario({ ...s, accounts: [{ ...s.accounts[0], kind: 'db' }] }).ok).toBe(false);
```
- [ ] **Step 4:** 실행 → FAIL. **Step 5:** 구현. **Step 6:** `npx vitest run src/config src/engine/__tests__/schema.test.ts` PASS, `npm run lint`, `npx tsc -b` 통과.
- [ ] **Step 7: Commit** `feat(sim): scaffold app, domain types, tax constants, schema`

### Task 2: 세금 순수 함수 (`src/engine/tax.ts`)

**Interfaces — Produces:**
```ts
distributionTaxRate(kind: AccountKind): number            // taxable_kr .154, taxable_us .15, else 0
distributionTax(gross:number, etf:Etf, kind:AccountKind): number // gross*(1-taxFreeRatio)*rate
pensionAgeRate(age:number, lifeAnnuity:boolean): number   // 종신형이면 min(나이세율, .033)
retirementIncomeReduction(yearIndex:number): number       // ≤10 .7, ≤20 .6, else .5
pensionPayoutLimit(balanceStartOfYear:number, yearIndex:number): number // yearIndex≥11 → Infinity, else bal/(11-yearIndex)*1.2
bucket3Tax(totalB3:number, age:number, lifeAnnuity:boolean): number // ≤15M → totalB3*ageRate, else totalB3*.165
isaSettlementTax(taxableIncome:number, isaType:'general'|'seomin'): number
usCapitalGainsTax(realizedGain:number): number
taxCreditRate(annualSalary:number): number
annualTaxCredit(i:{ pensionSavingsPersonal:number; irpPersonal:number; isaConversion:number; annualSalary:number }): { creditBase:number; credit:number }
```
`annualTaxCredit` 알고리즘(스펙 7-1절 3):
```
regular = min(min(ps, 6M) + irp, 9M)
limit   = 9M + min(0.1*conv, 3M)
creditBase = min(regular + conv, limit);  credit = creditBase * taxCreditRate(salary)
```

- [ ] **Step 1: 실패 테스트** (`src/engine/__tests__/tax.test.ts`)
```ts
expect(distributionTax(100_000, etf({taxFreeRatio:0.5}), 'taxable_kr')).toBeCloseTo(7_700);
expect(distributionTax(100_000, etf(), 'isa')).toBe(0);
expect(pensionAgeRate(69, false)).toBe(0.055); expect(pensionAgeRate(70, false)).toBe(0.044);
expect(pensionAgeRate(80, false)).toBe(0.033); expect(pensionAgeRate(60, true)).toBe(0.033);
expect(retirementIncomeReduction(10)).toBe(0.7); expect(retirementIncomeReduction(11)).toBe(0.6);
expect(retirementIncomeReduction(21)).toBe(0.5);
expect(pensionPayoutLimit(100_000_000, 1)).toBeCloseTo(12_000_000);
expect(pensionPayoutLimit(100_000_000, 11)).toBe(Infinity);
expect(bucket3Tax(15_000_000, 65, false)).toBeCloseTo(825_000);
expect(bucket3Tax(15_000_001, 65, false)).toBeCloseTo(2_475_000.165);
expect(isaSettlementTax(5_000_000, 'general')).toBeCloseTo(297_000);
expect(isaSettlementTax(3_000_000, 'seomin')).toBe(0);
expect(usCapitalGainsTax(3_500_000)).toBeCloseTo(220_000); expect(usCapitalGainsTax(1_000_000)).toBe(0);
expect(annualTaxCredit({pensionSavingsPersonal:6e6, irpPersonal:3e6, isaConversion:0, annualSalary:50e6}).credit).toBeCloseTo(1_485_000);
expect(annualTaxCredit({pensionSavingsPersonal:6e6, irpPersonal:3e6, isaConversion:0, annualSalary:55_000_001}).credit).toBeCloseTo(1_188_000);
expect(annualTaxCredit({pensionSavingsPersonal:8e6, irpPersonal:0, isaConversion:0, annualSalary:50e6}).creditBase).toBe(6e6);
expect(annualTaxCredit({pensionSavingsPersonal:6e6, irpPersonal:3e6, isaConversion:30e6, annualSalary:50e6}).credit).toBeCloseTo(1_980_000);
```
- [ ] **Step 2:** FAIL 확인. **Step 3:** 구현(상수는 `TAX`에서). **Step 4:** PASS. **Step 5: Commit** `feat(engine): tax rule functions`

### Task 3: 계좌 편입·위험비중 규칙 (`src/engine/accountRules.ts`)

**Interfaces:**
- Consumes: `Etf`, `Account`, `RegulationConfig`, `HoldingTarget`, `Warning`.
- Produces:
```ts
canHold(etf:Etf, kind:AccountKind): { ok:boolean; reason?:string }
effectiveClass(etf:Etf, reg:RegulationConfig): PensionClass
allocationMetrics(holdings:HoldingTarget[], etfs:Map<string,Etf>, reg:RegulationConfig): { riskyWeight:number; safeWeight:number; equityExposure:number; weightSum:number }
validateAllocation(account:Account, etfs:Map<string,Etf>, reg:RegulationConfig): { ok:boolean; issues:Warning[]; suggestion?:HoldingTarget[] }
suggestSafeAlternative(holdings:HoldingTarget[], etfs:Map<string,Etf>, reg:RegulationConfig, defaultSafeId?:string /* 'kodex-cd-rate-active' */): HoldingTarget[]
```
규칙(스펙 5.1): `canHold`는 계좌 규칙(dc_irp: US·레버리지·파생40%초과·excluded 불가 / pension_savings: US·레버리지 불가 / isa: US 불가 / taxable_kr: KR만 / taxable_us: US만) AND `etf.allowedAccounts.includes(kind)`. `effectiveClass`: 채권·금리형 safe, 채권혼합 `equityRatio <= safeMixEquityCap` safe 아니면 risky, TDF `tdfAsSafe` 따라, 그 외 `etf.pensionClass`. `suggestSafeAlternative`: risky 비중을 `riskCap/riskyWeight`로 비례 축소, 차액을 기존 safe 보유에 비중 비례로 가산, safe 보유가 없으면 `defaultSafeId` 항목 추가. 경고 코드: `NOT_ALLOWED`, `RISK_CAP_EXCEEDED`(dc_irp만), `MIX_RECLASSIFIED`, `WEIGHT_SUM`(|합−1|>1e-6), `EMPTY_HOLDINGS`(적립금>0인데 보유 없음).

- [ ] **Step 1: 실패 테스트** (`accountRules.test.ts`, 픽스처 `src/engine/__tests__/fixtures.ts`에 `nasdaq`(KR 해외주식 risky eq1), `bondmix50`(채권혼합 eq .5), `bondmix51`(eq .51), `tdf`(isTDF risky), `cd`(id 'kodex-cd-rate-active', 금리형 safe), `voo`(US), `lev`(isLeveraged))
```ts
expect(canHold(voo,'dc_irp').ok).toBe(false); expect(canHold(voo,'isa').ok).toBe(false);
expect(canHold(voo,'taxable_us').ok).toBe(true); expect(canHold(nasdaq,'taxable_us').ok).toBe(false);
expect(canHold(lev,'pension_savings').ok).toBe(false); expect(canHold(lev,'isa').ok).toBe(true);
expect(effectiveClass(bondmix50, reg)).toBe('safe'); expect(effectiveClass(bondmix51, reg)).toBe('risky');
expect(effectiveClass(tdf, reg)).toBe('safe'); expect(effectiveClass(tdf, {...reg, tdfAsSafe:false})).toBe('risky');
expect(effectiveClass(bondmix50, {...reg, safeMixEquityCap:0.4})).toBe('risky');
expect(allocationMetrics([{etfId:'nasdaq',weight:.7},{etfId:'bondmix50',weight:.3}], m, reg)).toMatchObject({riskyWeight:.7, safeWeight:.3, equityExposure:.85});
const v = validateAllocation(dc([{etfId:'nasdaq',weight:.8},{etfId:'bondmix50',weight:.2}]), m, reg);
expect(v.ok).toBe(false); expect(v.issues[0].code).toBe('RISK_CAP_EXCEEDED');
expect(v.suggestion).toEqual([{etfId:'nasdaq',weight:.7},{etfId:'bondmix50',weight:.3}]); // toBeCloseTo per weight
expect(suggestSafeAlternative([{etfId:'nasdaq',weight:1}], m, reg)).toEqual([{etfId:'nasdaq',weight:.7},{etfId:'kodex-cd-rate-active',weight:.3}]);
expect(validateAllocation(dc([{etfId:'nasdaq',weight:.7},{etfId:'cd',weight:.3}]), m, reg).ok).toBe(true); // 정확히 70%
expect(validateAllocation(isa([{etfId:'nasdaq',weight:1}]), m, reg).ok).toBe(true);
expect(validateAllocation(isa([{etfId:'nasdaq',weight:.5}]), m, reg).issues.map(i=>i.code)).toContain('WEIGHT_SUM');
```
- [ ] **Step 2:** FAIL. **Step 3:** 구현. **Step 4:** PASS. **Step 5: Commit** `feat(engine): account eligibility and risk-cap rules`

### Task 4: 보유분 연산 + 월 스텝 적립기 (`src/engine/holding.ts`, `src/engine/state.ts`, `src/engine/accumulate.ts`)

**Interfaces — Produces:**
```ts
// holding.ts
export interface HoldingState { etfId:string; value:number; costBasis:number; deferredTaxable:number }
monthlyPriceGrowth(etf:Etf): number   // 비TR: (1+expectedReturn−totalFee−expectedYield)^(1/12)−1, TR: (1+expectedReturn−totalFee)^(1/12)−1
growHolding(h:HoldingState, etf:Etf): HoldingState
  // gain = value*g. 비TR: deferred += gain*taxableGainRatio.
  // TR: yieldPart = value*((1+expectedYield)^(1/12)−1); deferred += (gain−yieldPart)*taxableGainRatio + yieldPart*(1−taxFreeRatio)
isDistributionMonth(freq:DistributionFreq, calendarMonth:number, months?:number[]): boolean // months 있으면 그 달들, 없으면 monthly 전부, quarterly 3/6/9/12, semiannual 6/12, annual 12, none 없음
  // 이 Task에서 types.ts Etf에 선택 필드 `distributionMonths?: number[]`, `distributionSchedule?: { recordDayRule:string; payDayRule:string; asOf:string; verified:boolean; sources:string[] }` 추가(EtfSchema도). distributionGross는 etf.distributionMonths를 넘긴다(횟수 = months.length).
distributionGross(h:HoldingState, etf:Etf, calendarMonth:number): number   // isTR이면 0, 아니면 value*expectedYield/횟수
buy(h:HoldingState, amount:number): HoldingState
sell(h:HoldingState, amount:number): { h:HoldingState; basisSold:number; deferredSold:number } // 비례 매도
// state.ts
export interface AccountState { id:string; kind:AccountKind; cash:number; holdings:HoldingState[];
  bucket1:number; bucket2:number; isaStartMonth:number; isaTaxableIncome:number; pensionYearOffset:number;
  realizedUsGainThisYear:number; personalContribThisYear:number }
initAccountState(a:Account): AccountState   // initialBalance를 목표 비중대로 배분, costBasis=initialCostBasis??initialBalance(비례), dc_irp DC subtype이면 bucket2=initialBalance, 그 외 연금은 initialBucket1/2
accountValue(s:AccountState): number
// accumulate.ts
export interface MonthCtx { monthIndex:number; calendarYear:number; calendarMonth:number; age:number;
  etfs:Map<string,Etf>; reg:RegulationConfig; options:Options }
allocateContribution(s:AccountState, targets:HoldingTarget[], amount:number, ctx:MonthCtx): AccountState
  // dc_irp + blockNewBuys + 현재 risky 가치비중 > riskCap → safe 목표에만 비례 배분(없으면 'kodex-cd-rate-active' 보유 추가); 보유 없음 → cash
growAndDistribute(s:AccountState, ctx:MonthCtx): { s:AccountState; distributionsGross:number; tax:number; taxableKrDistribution:number }
  // 성장 → 분배(세금 distributionTax). ISA는 isaTaxableIncome += gross*(1−taxFreeRatio). 재투자 ON → 세후액 같은 보유 buy, OFF → cash
forceRebalance(s:AccountState, targets:HoldingTarget[], ctx:MonthCtx): AccountState // risky 가치비중>riskCap이면 cap까지 risky 비례 매도→safe 목표 비례 매수(세금 없음)
```
ISA 과세소득 가격분: `growHolding`의 gain×taxableGainRatio를 ISA에서는 `isaTaxableIncome`에 더한다(손실이면 차감, 손익통산) — `growAndDistribute`가 처리.

- [ ] **Step 1: 실패 테스트** (`holding.test.ts`, `accumulate.test.ts`; 각 테스트는 12회 `growAndDistribute` 루프를 도는 헬퍼 `runMonths(s, n, ctxOverrides)` 사용)
```ts
// 1) 성장만: KR 국내주식 r=.1 fee 0 yield 0, 1,000,000 → 12개월 후 1,100,000
// 2) 월분배 yield .12 return .12(가격성장 0), taxable_kr 재투자 → 1e6*(1+0.01*(1-0.154))**12
// 3) 같은 조건 pension_savings → 1e6*1.01**12 ; 4) 재투자 OFF taxable_kr → holding 1e6, cash 101,520
// 5) taxFreeRatio .5 → 1e6*(1+0.01*(1-0.077))**12
// 6) TR return .12 yield .12 taxableGainRatio 0 taxFreeRatio 0 → value ≈1,120,000, deferredTaxable ≈120,000 (toBeCloseTo(…,0))
// 7) 분기 분배: isDistributionMonth('quarterly',3)===true, ('quarterly',4)===false, ('quarterly',4,[1,4,7,10])===true
// 8) blockNewBuys: dc 계좌 risky 800k/safe 200k, 적립 100k → risky 800k, safe 300k
// 9) blockNewBuys 미발동: risky 600k/safe 400k, 목표 .7/.3, 적립 100k → +70k/+30k
// 10) forceRebalance: risky 800k/safe 200k → 700k/300k
// 11) 보유 없음 계좌 적립 50k → cash 50k
// 12) sell 절반: value 1e6 basis 6e5 deferred 2e5 → basisSold 3e5, deferredSold 1e5
```
- [ ] **Step 2:** FAIL. **Step 3:** 구현. **Step 4:** PASS. **Step 5: Commit** `feat(engine): holdings and monthly accumulation step`

### Task 5: 연 단위 이벤트 (`src/engine/annual.ts`)

**Interfaces — Produces:**
```ts
yearEndTaxCredit(states:AccountState[], accounts:Account[], annualSalary:number, isaConversionThisYear:number): { refund:number; creditBase:number }
  // pension_savings personalContribThisYear 합 = ps, dc_irp 합 = irp. 공제 대상분은 계좌별 납입 비례로 bucket3(=암묵), 비공제분은 bucket1에 가산.
  // ISA 전환액 중 비공제분도 bucket1에 가산(전환 대상 계좌).
applyRefund(states, targetId:string|undefined, refund:number, ctx:MonthCtx, accounts:Account[]): AccountState[]  // 2월 호출, 대상 계좌 목표 비중으로 매수, personalContribThisYear 증가(연금저축이면 다음 해 공제 대상), ISA면 ISA 한도 계산에 포함
settleIsa(s:AccountState, account:Account, ctx:MonthCtx): { s:AccountState; tax:number; proceeds:number }
  // 미실현 과세분은 이미 isaTaxableIncome에 누적됨. tax=isaSettlementTax(max(0,isaTaxableIncome)); proceeds=value−tax; 계좌 리셋(잔액 0, 새 사이클 isaStartMonth=ctx.monthIndex+1, income 0)
transferIn(s:AccountState, targets:HoldingTarget[], amount:number, ctx:MonthCtx, opts:{ countsAsIsaConversion:boolean }): AccountState
harvestUsGains(s:AccountState): AccountState   // taxable_us: 미실현이익 중 (2.5M − realizedUsGainThisYear)까지 실현, basis 상향, 세금 0
usYearEndTax(s:AccountState): { s:AccountState; tax:number }  // usCapitalGainsTax(realizedUsGainThisYear), 카운터 리셋
contributionLimits(states, accounts, amountByAccount:Record<string,number>, year): { allowed:Record<string,number>; warnings:Warning[] }
  // 연금저축+dc_irp 개인 납입 연 18M, ISA 연 20M 초과분 잘라냄. 경고 'PENSION_LIMIT' | 'ISA_LIMIT'
```
- [ ] **Step 1: 실패 테스트** (`annual.test.ts`)
```ts
// 1) pension_savings 월 500k×12, 연봉 50M → refund 990,000, bucket1 0
// 2) 월 600k×12 → refund 990,000, bucket1 1,200,000
// 3) ISA 일반, 10,000,000, 해외ETF(taxableGainRatio 1) r=.1, 36개월 → isaTaxableIncome≈3,310,000, settleIsa tax≈129,690, proceeds≈13,180,310
// 4) 위 proceeds를 연금저축으로 전환(그 해 다른 납입 0), 연봉 50M → yearEndTaxCredit: creditBase≈10,318,031, refund≈1,702,475.1, bucket1≈2,862,279
// 5) harvest: taxable_us value 10M basis 6M → realized 2.5M, basis 8.5M; usYearEndTax tax 0
// 6) 실현 3.5M → tax 220,000
// 7) contributionLimits: 연금저축 월 2M×12 요청 → 마지막 달들 잘려 연 합계 18M, 경고 PENSION_LIMIT 1회
```
- [ ] **Step 2:** FAIL. **Step 3:** 구현. **Step 4:** PASS. **Step 5: Commit** `feat(engine): tax credits, ISA settlement/conversion, US gains, limits`

### Task 6: 연금 버킷·청산 가치·인출기 (`src/engine/valuation.ts`, `src/engine/withdrawal.ts`)

**Interfaces — Produces:**
```ts
// valuation.ts
pensionBuckets(s:AccountState): { b1:number; b2:number; b3:number } // value<b1+b2면 b1,b2 비례 축소, b3=0
liquidationValue(s:AccountState, ctx:{ age:number; pensionStartAge:number; options:Options }): number
  // taxable_kr: value − 0.154*Σmax(0,deferred); taxable_us: value − usCapitalGainsTax(unrealized − 0(연초 가정)); isa: value − isaSettlementTax(max(0,isaTaxableIncome));
  // 연금: b1 + b2*(1 − retirementIncomeTaxRate*0.7) + b3*(1 − pensionAgeRate(max(age,pensionStartAge), lifeAnnuity))
// withdrawal.ts
planYearWithdrawal(states:AccountState[], accounts:Account[], needNet:number, y:{ year:number; age:number; pensionStartAge:number; calendarYear:number; options:Options; etfs:Map<string,Etf> }):
  { states:AccountState[]; row:WithdrawalRow; tax:number }
```
티어 순서(스펙 5.4 + 7-1절 2·5), 각 티어 안에서는 계좌 입력 순서:
```
0 cash(모든 계좌 현금, 연금계좌 현금은 b3 취급하므로 제외: 비연금 계좌 현금만, 세금 0)
1 bucket1 (나이 무관)
— age < pensionStartAge 이면: taxable_us(실현이익 ≤2.5M 구간) → taxable_kr → taxable_us 나머지 → overLimit(b2 at 퇴직소득세 100%=retirementIncomeTaxRate, b3 at .165)
— age ≥ pensionStartAge 이면:
2 bucket2 (계좌별 연금수령한도 잔여 내, 세율 retirementIncomeTaxRate*reduction(yearIndex))
3 bucket3 (한도 잔여 내, 그해 모든 계좌 b3 누계 ≤15M, 세율 pensionAgeRate)
4 taxable_us 실현이익 2.5M까지 → 5 taxable_kr → 6 taxable_us 나머지(22%)
7 bucket3Excess (한도 내 추가 b3; 이 티어 사용 시 그해 b3 전액에 .165 적용 → 1·3티어 b3 세금 소급 재계산, 차액을 이 티어 tax에 기록)
8 overLimit (한도 초과 b2: 세율 retirementIncomeTaxRate, b3: .165 기타소득, 1,500만 판정 제외)
```
- yearIndex = calendarYear − (pensionStartAge 도달 연도) + 1 + account.pensionYearOffset. 한도 기준 잔액 = 해당 연 1월 인출 전 계좌 가치. 버킷 인출 순서 b1→b2→b3로 계좌 버킷 감소. 매도는 보유분 비례.
- gross-up: 각 티어에서 `net(gross)`가 단조이므로 이분탐색(정밀 1원, 최대 60회).
- 필요액 미충족 → `row.shortfall`.

- [ ] **Step 1: 실패 테스트** (`withdrawal.test.ts`)
```ts
// 1) pensionBuckets: value 5M, b1 4M, b2 4M → {b1:2.5M, b2:2.5M, b3:0}
// 2) 연금저축 b3만 100M, 65세, 개시 65, needNet 9,450,000 → bucket3 gross 10,000,000 tax 550,000
// 3) 한도: 같은 계좌 needNet 20M → bucket3 gross 12M까지(한도 100M/10*1.2), 나머지는 overLimit .165 → 총 gross: 12M + (20M−11.34M)/0.835
// 4) 순서: taxable_kr(국내주식, deferred 0) 50M + 연금저축 b3 100M, 65세 needNet 5M → 연금 bucket3에서만
// 5) 개시 전(60세, 개시 65): 같은 계좌들 needNet 5M → taxable_kr에서만, 세금 0
// 6) 개시 전 b1 2M 있음: needNet 5M → bucket1 2M 먼저, 나머지 taxable_kr 3M
// 7) b2: DC b2 100M, retirementIncomeTaxRate .05, yearIndex 1, needNet 9,650,000 → gross 10M, tax 350,000
// 8) 1,500만 경계: b3만 큰 계좌(한도 충분, yearIndex 11), 65세, taxable 없음, needNet = 15M*0.945 → tier bucket3 gross 15M; needNet 20M → bucket3Excess 사용, 그해 b3 총세금 = gross_total*.165
// 9) 손실 버킷 축소 케이스에서 음수 버킷 없음
// 10) liquidationValue: taxable_kr value 1.12M deferred 120k → 1,101,520
```
- [ ] **Step 2:** FAIL. **Step 3:** 구현. **Step 4:** PASS. **Step 5: Commit** `feat(engine): pension buckets, liquidation value, withdrawal planner`

### Task 7: 전체 시뮬레이션·비교·최대 인출액 (`src/engine/simulate.ts`, `src/engine/compare.ts`, `src/engine/index.ts`)

**Interfaces:**
- Consumes: Tasks 2–6 전부.
- Produces:
```ts
buildEtfMap(presets:Etf[], scenario:Scenario): Map<string,Etf>  // presets + customEtfs, etfOverrides 병합
validateScenario(s:Scenario, etfs:Map<string,Etf>, reg:RegulationConfig): { errors:Warning[]; warnings:Warning[] }
  // errors: AGE_ORDER(retirement ≤ current, endAge ≤ retirement), PENSION_AGE(<55), UNKNOWN_REF(refundTarget/isaMaturityTarget 없음)
  // warnings: validateAllocation 결과, UNKNOWN_ETF, LIFE_ANNUITY_NOTE(lifeAnnuity ON)
simulate(s:Scenario, presets:Etf[]): SimulationResult
compareScenarios(s:Scenario, presets:Etf[]): { base:SimulationResult; allTaxable:SimulationResult; noReinvest:SimulationResult;
  taxAlphaAtRetirement:number; taxAlphaLifetime:number }
toAllTaxable(s:Scenario): Scenario   // isa/pension_savings/dc_irp → taxable_kr(id·holdings 유지, DC 회사부담금 유지), reinvestTaxRefund false, isa 설정 제거
solveMaxWithdrawal(s:Scenario, presets:Etf[]): number   // 실질 월액, 이분탐색 [0, atRetirement.afterTaxReal/12], 정밀 10,000원, 조건 depletionAge===null
```
`simulate` 월 루프(monthIndex 0..(endAge−currentAge)*12−1; age = currentAge + m/12; calendarMonth = ((startMonth−1+m)%12)+1):
1. 1월(또는 m=0): 급여·적립 증액 적용(첫 해 제외), US 실현 카운터 리셋은 usYearEndTax에서.
2. 적립기(age < retirementAge): 개인 적립(contributionLimits 통과분) + DC 회사부담금(salary*rate/12) → allocateContribution. 2월이면 직전 연도 refund를 `applyRefund`(옵션 ON).
3. 인출기(age ≥ retirementAge): 은퇴 첫 달에 진행 중 ISA 정산·이전. 매 1월(및 은퇴 첫 달) `planYearWithdrawal(needNet = max(0, (target − other)*12*priceIndex))`.
4. 모든 계좌 `growAndDistribute`.
5. ISA 사이클 만기(m − isaStartMonth + 1 + isaElapsedMonths(첫 사이클만) == cycleYears*12) → settleIsa → transferIn(대상) (toPension이면 isaConversion 기록).
6. 12월: forceRebalance(정책), harvest(옵션), usYearEndTax, yearEndTaxCredit(적립기만), 금융소득 경고(taxable 분배+taxable_kr 실현 과세분 > 20M → `FIN_INCOME_OVER_20M`), YearSummary 기록.
- priceIndex = (1+inflation)^(m/12). afterTaxValueReal = Σ liquidationValue / priceIndex.
- atRetirement는 은퇴 첫 달 처리 직전 상태로 기록. depletionAge = 첫 shortfall>0 행의 age.
- Tax-Alpha: atRetirement = (B.cumTax+B.liqTax) − (A.cumTax+A.liqTax) + A.cumRefund; lifetime = (B.totalTax+B.endLiq) − (A.totalTax+A.endLiq) + A.totalRefund. (A=base, B=allTaxable)

- [ ] **Step 1: 실패 테스트** (`simulate.test.ts`)
```ts
// 1) 수익 0·물가 0·taxable_kr 120M, 은퇴 60 종료 70(현재 60), 목표 1,000,000 → depletionAge null; 1,100,000 → depletionAge ≈ 69
// 2) solveMaxWithdrawal 같은 조건 → toBeCloseTo(1_000_000, -4)
// 3) 수익 0, 연금저축 월 500k, 35→36세 1년, 연봉 50M, refund 재투자 ON→연금저축 → 2월 refund 990,000 반영, base.atRetirement.cumulativeRefund 990,000
// 4) compare: 위 조건에서 allTaxable은 refund 0, taxAlphaAtRetirement ≥ 990,000
// 5) validateScenario: retirementAge 30 < currentAge 35 → errors[0].code 'AGE_ORDER'; pensionStartAge 50 → 'PENSION_AGE'
// 6) 없는 ETF id 보유 → warnings에 UNKNOWN_ETF, simulate가 throw 안 함
// 7) errors 있는 시나리오 simulate → years [] 이고 errors 채워짐
// 8) 결정론: simulate 두 번 결과 toEqual
// 9) noReinvest: yield 있는 ETF에서 base.atRetirement.value > noReinvest.atRetirement.value
```
- [ ] **Step 2:** FAIL. **Step 3:** 구현. **Step 4:** PASS(+ 전체 `npx vitest run src/engine`). **Step 5: Commit** `feat(engine): full simulation, scenario comparison, max withdrawal solver`

### Task 8: ETF 프리셋 데이터 + 기본 시나리오 (`src/data/etfPresets.json`, `src/data/defaultScenario.ts`)

리서치 결과 `docs/superpowers/research/etfPresets.research.json`(저장소 루트 기준, 필드가 `Etf`와 동일 → 그대로 복사. `totalFee`는 공시 총보수이며 합성·기타비용 포함 TER이 아님을 notes에 유지)를 정규화해 반영. id는 아래로 고정:
`tiger-us-nasdaq100, tiger-us-sp500, kodex-us-sp500, tiger-us-dividend-dowjones, sol-us-dividend-dowjones, tiger-us-phil-semicon, kodex-200, rise-large-high-div10-tr, sol-korea-high-div, kodex-us-div-covered-call-active, kodex-200-target-weekly-cc, kodex-fin-high-div-top10-target-weekly-cc, kodex-200-ust-mixed50, ace-us-sp500-ust-mixed50-active, ace-us-nasdaq100-ust-mixed50-active, tiger-us-tech-top10-bond-mixed, tiger-us-sp500-ust-mixed50, kodex-samsung-skhynix-bond-mixed50, rise-samsung-skhynix-bond-mixed50, kodex-samsung-bond-mixed, kodex-aggregate-bond-aa-active, ace-us-30y-ust-active-h, tiger-short-msb, kodex-short-bond-plus, kodex-cd-rate-active, kodex-kofr-rate-active, kodex-money-market-active, tiger-money-market-active, kodex-tdf2050-active, voo, qqq, schd, jepi, tlt, sgov, soxl`
기본 시나리오(가정값, UI에 “예시” 표시): 35세, 은퇴 60, 연금 개시 60, 종료 95, 연봉 60M(+3%), 물가 2.5%, 적립 증액 2%, 기타 월소득(실질) 1,000,000(국민연금 가정), 시작 2027-01.
계좌: 일반국내 월 300k `kodex-200` 1.0 / 해외직투 월 300k `voo` .7 `schd` .3 / ISA 일반 월 1.5M `tiger-us-nasdaq100` .6 `sol-us-dividend-dowjones` .4, 3년, toPension→연금저축 / 연금저축 월 500k `tiger-us-sp500` 1.0 / DC 초기 20M, 회사 1/12, 개인 월 250k `tiger-us-sp500` .5 `tiger-us-nasdaq100` .2 `ace-us-sp500-ust-mixed50-active` .3. 환급 재투자 ON → 연금저축. 목표 인출 월 3,000,000(실질). retirementIncomeTaxRate .05.

- [ ] **Step 1: 실패 테스트** (`src/data/__tests__/presets.test.ts`)
```ts
// 모든 항목 EtfSchema 통과, id 유일, 위 id 목록과 집합 동일
// listing 'US' → allowedAccounts == ['taxable_us'] && taxableGainRatio 0
// category '채권혼합' && pensionClass 'safe' → equityRatio <= 0.5
// soxl.pensionClass 'excluded' && isLeveraged
// 'kodex-cd-rate-active' 존재 && effectiveClass safe
// defaultScenario: parseScenario ok, validateScenario errors 0, 모든 보유 canHold ok, DC validateAllocation ok
// simulate(defaultScenario) 실행 시간 < 1500ms, solveMaxWithdrawal < 5000ms
```
- [ ] **Step 2:** FAIL. **Step 3:** JSON·기본 시나리오 작성(미검증 필드는 `verified:false`, `notes`에 사유). **Step 4:** PASS. **Step 5: Commit** `feat(data): ETF presets and default scenario`

### Task 9: 상태·영속화 (`src/state/store.ts`, `src/state/persistence.ts`, `src/lib/format.ts`)

**Interfaces — Produces:**
```ts
// persistence.ts
STORAGE_KEY = 'ra-retire-sim:v1'
loadScenario(storage:Storage): Scenario | null    // parseScenario 실패 시 null
saveScenario(storage:Storage, s:Scenario): void
exportScenarioJson(s:Scenario): string            // JSON.stringify(s, null, 2)
importScenarioJson(text:string): { ok:true; scenario:Scenario } | { ok:false; error:string }
// store.ts (zustand)
useSimStore: { scenario:Scenario; setProfile(p:Partial<Profile>); setOptions(o:Partial<Options>);
  upsertAccount(a:Account); removeAccount(id:string); setRegulationId(id:string); upsertCustomRegulation(r:RegulationConfig);
  upsertEtf(e:Etf /* custom 또는 override */); resetEtf(id:string); replaceScenario(s:Scenario); resetToDefault() }
  // 변경 시 500ms 디바운스 saveScenario(localStorage). 초기값 loadScenario ?? defaultScenario
useSimulation(): { result:ReturnType<typeof compareScenarios>; validation:ReturnType<typeof validateScenario> } // useMemo 기반
// format.ts
formatKrw(n:number): string; formatPct(n:number, digits?:number): string
```
- [ ] **Step 1: 실패 테스트** (`persistence.test.ts`, `format.test.ts`)
```ts
expect(importScenarioJson(exportScenarioJson(def))).toEqual({ok:true, scenario:def});
expect(importScenarioJson('{bad').ok).toBe(false);
expect(importScenarioJson(JSON.stringify({schemaVersion:2})).ok).toBe(false);
// 메모리 Storage 목: save → load 동일, 손상 값 → null
expect(formatKrw(1_234_000_000)).toBe('12.3억'); expect(formatKrw(12_340_000)).toBe('1,234만'); expect(formatKrw(9_999)).toBe('9,999원');
expect(formatPct(0.0525)).toBe('5.3%');
```
- [ ] **Step 2:** FAIL. **Step 3:** 구현. **Step 4:** PASS. **Step 5: Commit** `feat(state): zustand store, localStorage persistence, import/export`

### Task 10: UI 셸 + 시뮬레이터 탭(KPI·3중 비교·계좌 차트·경고) 

**Files:** `src/App.tsx`, `src/ui/Layout.tsx`, `src/ui/tabs/SimulatorTab.tsx`, `src/ui/components/{KpiCard,ComparisonChart,AccountAreaChart,WarningList,ProfileForm,NumberField}.tsx`, `src/ui/chartTheme.ts`
- 구현 전 `dataviz` 스킬을 Skill 도구로 읽고 팔레트·마크·툴팁 규칙을 `chartTheme.ts`에 반영.
- 탭: 시뮬레이터 / 계좌·포트폴리오 / 인출 계획 / ETF 프리셋 / 규제 시나리오 / 배당 캘린더(Task 12b에서 내용 구현, 여기서는 탭 자리만). 헤더 우측: “저장됨” 표시, Export(파일 다운로드 `retirement-scenario.json`), Import(파일 선택 → `importScenarioJson`, 실패 시 오류 배너).
- 시뮬레이터 탭: ProfileForm(현재/은퇴/연금개시/종료 나이, 연봉·상승률, 물가, 적립 증액률, 기타 월소득, 실질 토글, 재투자 토글, 환급 재투자 토글+대상, US 수확 토글, 종신형 토글+경고 문구 “연금저축펀드/IRP는 종신형 선택 불가, 보험사 종신연금 이전 가정”, 퇴직소득세 실효세율). KPI 4개: 은퇴 시 세후 실질자산, 평생 Tax-Alpha(보조: 은퇴 시점), 월 인출 가능액(실질, solveMaxWithdrawal), 자산 고갈 나이(없으면 “종료 나이까지 유지”). ComparisonChart: x=나이, y=afterTaxValue(Real 토글), 3선(절세+재투자 / 전액 일반 / 배당 미재투자), 은퇴 나이 기준선. AccountAreaChart: base.years byAccount 누적 영역. WarningList: validation errors/warnings + result.warnings, 미검증 프리셋 사용 시 경고.
- [ ] **Step 1: 실패 테스트** (`src/ui/__tests__/app.test.tsx`, jsdom; Recharts는 `ResponsiveContainer`를 테스트에서 고정 크기로 모킹)
```tsx
render(<App/>);
expect(screen.getByText('은퇴 시 세후 실질자산')).toBeInTheDocument();
expect(screen.getByText(/Tax-Alpha/)).toBeInTheDocument();
expect(screen.getByRole('tab', {name:'인출 계획'})).toBeInTheDocument();
// 은퇴 나이를 현재 나이보다 작게 입력 → 오류 문구 표시, 크래시 없음
```
- [ ] **Step 2:** FAIL. **Step 3:** 구현. **Step 4:** PASS + `npm run build`. **Step 5: Commit** `feat(ui): app shell and simulator dashboard`

### Task 11: 계좌·포트폴리오 탭

**Files:** `src/ui/tabs/AccountsTab.tsx`, `src/ui/components/{AccountCard,HoldingsEditor,RiskBar}.tsx`
- 계좌 추가(종류 선택), 삭제, 필드 편집(초기잔액·원가·월 적립·ISA 유형/사이클/만기처리/대상·DC 회사 부담률·버킷 초기값·연금 연차 오프셋, 기존 ISA 경과개월/누적소득).
- HoldingsEditor: `canHold` 통과 ETF만 선택지에 표시, 비중 % 입력, 합계 표시.
- 저장 시 `validateAllocation` 실패(RISK_CAP_EXCEEDED)면 **저장 거부**, 메시지 + “안전자산 대체안 적용” 버튼(suggestion 적용).
- RiskBar(dc_irp·연금 계좌): 규제 위험비중 vs 실질 주식노출 두 막대 + cap 기준선. MIX_RECLASSIFIED 경고 표시.
- [ ] **Step 1: 실패 테스트** (`accounts.test.tsx`)
```tsx
// DC 카드에서 nasdaq 비중 80% 입력 후 저장 → '위험자산 한도' 문구, 스토어 미변경
// '안전자산 대체안 적용' 클릭 → 비중 70/30으로 바뀌고 저장 가능
// ISA 계좌 ETF 선택지에 'VOO' 없음
```
- [ ] **Step 2–4:** FAIL→구현→PASS. **Step 5: Commit** `feat(ui): accounts and portfolio editor with risk-cap enforcement`

### Task 12: 인출 계획·ETF 프리셋·규제 시나리오 탭

**Files:** `src/ui/tabs/{WithdrawalTab,EtfPresetsTab,RegulationTab}.tsx`
- 인출 계획: 목표 실질 월액 입력, “최대 지속 가능액으로 설정” 버튼, 연도별 표(나이, 필요액, 원천별 gross·세금, 부족액), 순서 가이드 텍스트(Task 6 티어 순서를 사용자 말로: “①세액공제 안 받은 원금 → ②퇴직금 재원(퇴직소득세 30~50% 감면) → ③연 1,500만 원까지 연금소득세 3.3~5.5% → 해외직투 250만 공제 → 일반계좌 → 1,500만 초과분(16.5%)”).
- ETF 프리셋: 검색·카테고리 필터 표, 행 편집(모달/인라인) → `upsertEtf`, “원복” → `resetEtf`, 새 ETF 추가, `verified:false` 배지, asOf·출처 링크.
- 규제 시나리오: 프리셋 + 사용자 정의 규제 설정 편집(riskCap, safeMixEquityCap 0.4/0.5, tdfAsSafe, overLimitPolicy), 최대 3개 선택 → 각 규제로 `simulate`한 KPI 표 비교, 미확정 설정 배지.
- [ ] **Step 1: 실패 테스트** (`tabs.test.tsx`)
```tsx
// 인출 탭: '최대 지속 가능액으로 설정' 클릭 → 목표 입력값이 solveMaxWithdrawal 결과로 바뀜
// 프리셋 탭: 'VOO' 검색 → 1행; 총보수 편집 후 원복 → 원래 값
// 규제 탭: 'IRP 완화' 선택 시 '미확정' 배지 표시, 비교 표 2행
```
- [ ] **Step 2–4:** FAIL→구현→PASS. **Step 5: Commit** `feat(ui): withdrawal plan, ETF preset manager, regulation comparison`

### Task 12b: 배당 캘린더 (`src/engine/dividendCalendar.ts`, `src/ui/tabs/DividendCalendarTab.tsx`) — 스펙 6-1절

**Interfaces — Produces:**
```ts
export interface CalendarCell { month:number; gross:number; netByKind:Partial<Record<AccountKind, number>> }
distributionCalendar(etf:Etf, amount:number, kinds:AccountKind[]): CalendarCell[]  // 12개 셀(1~12월), 가격 변동 없음 가정, gross=distributionGross({value:amount…}, etf, m), net = gross − distributionTax(gross, etf, kind); kinds 중 canHold 실패는 제외
```
- 데이터: `docs/superpowers/research/distributionSchedule.research.json`의 `distributionMonths`·`recordDayRule`·`payDayRule`·`asOf`·`verified`·`sources`를 `etfPresets.json` 각 항목의 `distributionMonths`/`distributionSchedule`로 병합(검증 안 된 항목은 verified:false 유지).
- UI: 행=분배 ETF, 열=1~12월 달력 그리드(분배 월 표시, 툴팁 기준일 규칙, 미확인 배지), ETF·금액 선택 → 계좌별 월 세후 수령 표 + 묶음 막대차트(dataviz 규칙), 금액 기본값 = 시나리오 내 해당 ETF 보유 금액 합(초기잔액 기준) 없으면 10,000,000.
- [ ] **Step 1: 실패 테스트** (`dividendCalendar.test.ts`, `calendar.test.tsx`)
```ts
// 월배당 yield .12, taxFreeRatio 0, 12,000,000 → 매월 gross 120,000, taxable_kr net 101,520, isa net 120,000
// 커버드콜 taxFreeRatio .8, 월 gross 100,000 → taxable_kr net 96,920
// 분기 distributionMonths [1,4,7,10] → 1·4·7·10월만 gross>0
// US ETF + kinds ['taxable_kr','taxable_us'] → netByKind에 taxable_us만(net = gross*0.85)
// UI: 탭 렌더 시 '배당 캘린더' 제목, verified:false ETF 행에 '미확인' 배지
```
- [ ] **Step 2–4:** FAIL→구현→PASS. **Step 5: Commit** `feat(sim): dividend calendar with per-account after-tax payouts`

### Task 13: 최종 검증

- [ ] `cd retirement-sim && npm run lint && npx tsc -b && npm test && npm run build` 모두 통과.
- [ ] `npx vite preview` 후 Playwright로 6개 탭 스크린샷(deviceScaleFactor 1) 확인, 콘솔 오류 0.
- [ ] `retirement-sim/README.md`: 실행 방법, 가정·단순화 목록(스펙 1절 비목표, 7-1절), 규정 기준일·출처.
- [ ] Commit `docs(sim): README with assumptions and sources`
