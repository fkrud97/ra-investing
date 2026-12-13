import { TAX } from '../config/taxRules';
import { getRegulation } from '../config/regulation';
import { validateAllocation } from './accountRules';
import { INPUT_BOUNDS as B, inRange, isAmount, type Range } from './bounds';
import { allocateContribution, forceRebalance, growAndDistribute, type MonthCtx } from './accumulate';
import {
  applyRefund, contributionLimits, harvestUsGains, recordContribution, settleIsa, transferIn, usYearEndTax,
  yearEndTaxCredit,
} from './annual';
import { accountValue, initAccountState, type AccountState } from './state';
import { isPensionKind, liquidationValue } from './valuation';
import { planYearWithdrawal } from './withdrawal';
import type {
  Account, Etf, RegulationConfig, Scenario, SimulationResult, Warning, WithdrawalRow, YearSummary,
} from './types';

/** Shortfall below 1 won is treated as float noise, not depletion. */
const SHORTFALL_TOLERANCE = 1;
const SOLVER_STEP = 10_000;

/** Presets, then customEtfs (add or replace by id), then etfOverrides merged onto existing ids. */
export function buildEtfMap(presets: Etf[], scenario: Pick<Scenario, 'customEtfs' | 'etfOverrides'>): Map<string, Etf> {
  const map = new Map<string, Etf>();
  for (const e of presets) map.set(e.id, e);
  for (const e of scenario.customEtfs) map.set(e.id, e);
  for (const [id, patch] of Object.entries(scenario.etfOverrides)) {
    const cur = map.get(id);
    if (cur) map.set(id, { ...cur, ...patch, id });
  }
  return map;
}

/** Range/finiteness checks; anything out of range would make the month loop meaningless or unbounded. */
function boundsErrors(s: Scenario, etfs: Map<string, Etf>, reg: RegulationConfig): Warning[] {
  const errors: Warning[] = [];
  const bad = (field: string, accountId?: string): void => {
    errors.push({
      code: 'OUT_OF_RANGE', ...(accountId ? { accountId } : {}),
      message: `입력값이 허용 범위를 벗어났습니다: ${field}`,
    });
  };
  const range = (v: number | undefined, r: Range, field: string, accountId?: string): void => {
    if (v !== undefined && !inRange(v, r)) bad(`${field} (${r.min}~${r.max})`, accountId);
  };
  const amt = (v: number | undefined, field: string, accountId?: string): void => {
    if (v !== undefined && !isAmount(v)) bad(`${field} (0 이상)`, accountId);
  };
  const p = s.profile;
  range(p.currentAge, B.age, '현재 나이');
  range(p.retirementAge, B.age, '은퇴 나이');
  range(p.pensionStartAge, B.age, '연금 개시 나이');
  range(p.endAge, B.age, '종료 나이');
  amt(p.annualSalary, '연봉');
  range(p.salaryGrowth, B.rate, '연봉 상승률');
  range(p.inflation, B.rate, '물가상승률');
  range(p.contributionGrowth, B.rate, '납입액 증가율');
  amt(p.otherMonthlyIncomeReal, '기타 월소득');
  if (!Number.isInteger(p.startYear)) bad('시작 연도 (정수)');
  range(p.startYear, B.startYear, '시작 연도');
  if (!Number.isInteger(p.startMonth)) bad('시작 월 (정수)');
  range(p.startMonth, B.startMonth, '시작 월');
  const o = s.options;
  range(o.retirementIncomeTaxRate, B.fraction, '퇴직소득세 실효세율');
  amt(o.targetMonthlyWithdrawalReal, '목표 월 인출액');
  range(reg.riskCap, B.fraction, '위험자산 한도');
  range(reg.safeMixEquityCap, B.fraction, '안전자산 주식비중 한도');
  for (const a of s.accounts) {
    amt(a.initialBalance, `${a.label} 초기 잔액`, a.id);
    amt(a.initialCostBasis, `${a.label} 취득원가`, a.id);
    amt(a.monthlyContribution, `${a.label} 월 납입액`, a.id);
    amt(a.initialBucket1, `${a.label} 과세제외 원금`, a.id);
    amt(a.initialBucket2, `${a.label} 이연퇴직소득`, a.id);
    range(a.employerContributionRate, B.fraction, `${a.label} 회사 부담률`, a.id);
    range(a.isaCycleYears, B.isaCycleYears, `${a.label} ISA 만기 주기(년)`, a.id);
    range(a.isaElapsedMonths, B.isaElapsedMonths, `${a.label} ISA 경과 개월`, a.id);
    range(a.pensionYearOffset, B.pensionYearOffset, `${a.label} 연금수령연차 오프셋`, a.id);
    if (a.initialIsaTaxableIncome !== undefined && !Number.isFinite(a.initialIsaTaxableIncome)) {
      bad(`${a.label} ISA 과세소득`, a.id);
    }
    for (const h of a.holdings) range(h.weight, B.fraction, `${a.label} ${h.etfId} 비중`, a.id);
  }
  for (const e of etfs.values()) {
    range(e.expectedReturn, B.rate, `${e.name} 기대수익률`);
    range(e.expectedYield, B.fraction, `${e.name} 분배율`);
    range(e.totalFee, B.fraction, `${e.name} 총보수`);
    range(e.equityRatio, B.fraction, `${e.name} 주식비중`);
    range(e.taxableGainRatio, B.fraction, `${e.name} 과세대상 비율`);
    range(e.taxFreeRatio, B.fraction, `${e.name} 비과세 비율`);
  }
  return errors;
}

export function validateScenario(
  s: Scenario, etfs: Map<string, Etf>, reg: RegulationConfig,
): { errors: Warning[]; warnings: Warning[] } {
  const bounds = boundsErrors(s, etfs, reg);
  // Out-of-range input: report only that (further checks could be meaningless, e.g. NaN ages).
  if (bounds.length > 0) return { errors: bounds, warnings: [] };
  const errors: Warning[] = [];
  const warnings: Warning[] = [];
  const p = s.profile;
  // Also checked on the rounded month grid: fractional ages could otherwise leave no retirement month.
  const retMonths = Math.round((p.retirementAge - p.currentAge) * 12);
  const totalMonths = Math.round((p.endAge - p.currentAge) * 12);
  if (p.retirementAge < p.currentAge || p.endAge <= p.retirementAge || retMonths >= totalMonths) {
    errors.push({
      code: 'AGE_ORDER',
      message: '나이 순서가 올바르지 않습니다: 현재 나이 ≤ 은퇴 나이 < 종료 나이여야 합니다.',
    });
  }
  if (p.pensionStartAge < TAX.minPensionStartAge.value) {
    errors.push({ code: 'PENSION_AGE', message: `연금 개시 나이는 ${TAX.minPensionStartAge.value}세 이상이어야 합니다.` });
  }
  const ids = new Set(s.accounts.map((a) => a.id));
  const o = s.options;
  if (o.reinvestTaxRefund && o.refundTargetAccountId !== undefined && !ids.has(o.refundTargetAccountId)) {
    errors.push({ code: 'UNKNOWN_REF', message: `환급금 재투자 대상 계좌(${o.refundTargetAccountId})가 없습니다.` });
  }
  for (const a of s.accounts) {
    if (a.kind === 'isa' && a.isaMaturityTargetId !== undefined && !ids.has(a.isaMaturityTargetId)) {
      errors.push({
        code: 'UNKNOWN_REF', accountId: a.id,
        message: `${a.label}: ISA 만기 이전 대상 계좌(${a.isaMaturityTargetId})가 없습니다.`,
      });
    }
    const target = a.kind === 'isa' ? s.accounts.find((x) => x.id === a.isaMaturityTargetId && x.id !== a.id) : undefined;
    if (target && a.isaMaturityAction === 'toPension' && !isPensionKind(target.kind)) {
      errors.push({
        code: 'INVALID_ISA_TARGET', accountId: a.id,
        message: `${a.label}: 연금 전환 대상(${target.label})이 연금계좌(연금저축·IRP/DC)가 아닙니다.`,
      });
    } else if (target && a.isaMaturityAction !== 'toPension' && isPensionKind(target.kind)) {
      warnings.push({
        code: 'INVALID_ISA_TARGET', accountId: a.id,
        message: `${a.label}: 만기 처리 방식이 '연금 전환'이 아니어서 ${target.label}(으)로의 이전은 전환 세액공제 없이 과세제외 원금으로 처리됩니다.`,
      });
    }
    warnings.push(...validateAllocation(a, etfs, reg).issues);
    const unknown = a.holdings.filter((h) => !etfs.has(h.etfId)).map((h) => h.etfId);
    if (unknown.length > 0) {
      warnings.push({
        code: 'UNKNOWN_ETF', accountId: a.id,
        message: `${a.label}: 알 수 없는 ETF(${unknown.join(', ')})는 무시되고 해당 비중은 현금으로 남습니다.`,
      });
    }
  }
  if (o.lifeAnnuity) {
    warnings.push({
      code: 'LIFE_ANNUITY_NOTE',
      message: '종신형 세율은 연금 개시 시 보험사 종신연금으로 이전한다는 가정입니다(연금저축펀드·IRP에서는 선택 불가).',
    });
  }
  return { errors, warnings };
}

function emptyResult(errors: Warning[], warnings: Warning[]): SimulationResult {
  return {
    years: [], withdrawals: [],
    atRetirement: { value: 0, afterTax: 0, afterTaxReal: 0, cumulativeTax: 0, liquidationTax: 0, cumulativeRefund: 0 },
    lifetime: { totalTax: 0, totalRefund: 0, endAfterTax: 0, endLiquidationTax: 0 },
    depletionAge: null, warnings, errors,
  };
}

/** Only an explicit 'toPension' action into a pension account is an ISA conversion (validated above). */
function isaCountsAsConversion(a: Account, target: Account): boolean {
  return a.isaMaturityAction === 'toPension' && isPensionKind(target.kind);
}

const receivesEmployer = (a: Account): boolean =>
  a.subtype === 'DC' && (a.kind === 'dc_irp' || a.kind === 'taxable_kr');

export function simulate(s: Scenario, presets: Etf[]): SimulationResult {
  const etfs = buildEtfMap(presets, s);
  const reg = getRegulation(s.regulationId, s.customRegulations);
  const v = validateScenario(s, etfs, reg);
  if (v.errors.length > 0) return emptyResult(v.errors, v.warnings);

  const { profile: p, options, accounts } = s;
  const warnings: Warning[] = [...v.warnings];
  const seen = new Set<string>();
  const warn = (list: Warning[]): void => {
    for (const w of list) {
      const key = `${w.code}|${w.accountId ?? ''}|${w.year ?? ''}`;
      if (seen.has(key)) continue;
      seen.add(key);
      warnings.push(w);
    }
  };

  const totalMonths = Math.round((p.endAge - p.currentAge) * 12);
  const retM = Math.round((p.retirementAge - p.currentAge) * 12);
  const calYearOf = (m: number): number => p.startYear + Math.floor((p.startMonth - 1 + m) / 12);
  const pensionStartCalendarYear = calYearOf(Math.round((p.pensionStartAge - p.currentAge) * 12));
  const priceIndexAt = (m: number): number => (1 + p.inflation) ** (m / 12);
  const refundTargetId = options.refundTargetAccountId ?? accounts.find((a) => isPensionKind(a.kind))?.id;
  const refundTarget = accounts.find((a) => a.id === refundTargetId);

  let states: AccountState[] = accounts.map((a) => initAccountState(a, etfs));

  /** `monthsDone`: months completed so far (ISA holding period = monthsDone − isaStartMonth). */
  const liquidationTotal = (age: number, monthsDone: number): { value: number; afterTax: number } => {
    let value = 0, afterTax = 0;
    for (let i = 0; i < states.length; i++) {
      value += accountValue(states[i]);
      afterTax += liquidationValue(states[i], {
        age, pensionStartAge: p.pensionStartAge, options, isaType: accounts[i].isaType,
        isaElapsedMonths: monthsDone - states[i].isaStartMonth,
      });
    }
    return { value, afterTax };
  };

  const years: YearSummary[] = [];
  const withdrawals: WithdrawalRow[] = [];
  let cumulativeTax = 0;
  let cumulativeRefund = 0;
  let pendingRefund = 0;
  let yearsElapsed = 0;
  let atRetirement: SimulationResult['atRetirement'] | null = null;
  const unknownIsaTarget = new Set<string>();

  // Per-year accumulators
  let yStartAge = p.currentAge;
  /** True once the current calendar year contained at least one accumulation (pre-retirement) month. */
  let yHadAccumulation = false;
  let yContrib = 0, yEmployer = 0, yDistGross = 0, yTax = 0, yRefund = 0, yWithdrawNet = 0, yFinIncome = 0;

  /**
   * Settle an ISA and move its proceeds to the configured target (or keep them as ISA cash).
   * `elapsed` = months held in this cycle. Below the 3-year minimum (forced settlement at retirement) it is a
   * 중도해지 (R13): 15.4% tax, and money moved to a pension account is uncredited principal (bucket1), not a conversion.
   */
  const matureIsa = (i: number, ctx: MonthCtx, elapsed: number): void => {
    const a = accounts[i];
    const early = elapsed < TAX.isaMinHoldingMonths.value;
    const r = settleIsa(states[i], a, ctx, { early });
    yTax += r.tax;
    cumulativeTax += r.tax;
    const ti = a.isaMaturityTargetId === undefined ? -1 : accounts.findIndex((x) => x.id === a.isaMaturityTargetId);
    if (ti < 0 || ti === i) {
      states[i] = { ...r.s, cash: r.proceeds };
      if (r.proceeds > 0 && !unknownIsaTarget.has(a.id)) {
        unknownIsaTarget.add(a.id);
        warn([{
          code: 'UNKNOWN_REF', accountId: a.id,
          message: `${a.label}: ISA 만기 이전 대상 계좌가 지정되지 않아 정산금이 ISA 현금으로 남습니다.`,
        }]);
      }
      return;
    }
    states[i] = r.s;
    if (r.proceeds > 0) {
      const conversion = !early && isaCountsAsConversion(a, accounts[ti]);
      states[ti] = transferIn(states[ti], accounts[ti].holdings, r.proceeds, ctx, {
        countsAsIsaConversion: conversion,
        // Non-conversion money into a pension account never earns a credit: tax-free principal (bucket1).
        uncredited: !conversion && isPensionKind(accounts[ti].kind),
      });
    }
  };

  for (let m = 0; m < totalMonths; m++) {
    const calendarMonth = ((p.startMonth - 1 + m) % 12) + 1;
    const calendarYear = calYearOf(m);
    const age = p.currentAge + m / 12;
    const retired = m >= retM;
    if (calendarMonth === 1 && m > 0) {
      yearsElapsed++;
      yStartAge = age;
      yHadAccumulation = false;
    }
    if (!retired) yHadAccumulation = true;
    const salary = p.annualSalary * (1 + p.salaryGrowth) ** yearsElapsed;
    const ctx: MonthCtx = { monthIndex: m, calendarYear, calendarMonth, age, etfs, reg, options };

    if (m === retM) {
      const { value, afterTax } = liquidationTotal(age, m);
      atRetirement = {
        value, afterTax, afterTaxReal: afterTax / priceIndexAt(m), cumulativeTax,
        liquidationTax: value - afterTax, cumulativeRefund,
      };
    }

    // Previous year's tax-credit refund arrives in February.
    if (calendarMonth === 2 && pendingRefund > 0 && refundTarget) {
      const lim = contributionLimits(states, [refundTarget], { [refundTarget.id]: pendingRefund }, calendarYear);
      warn(lim.warnings);
      states = applyRefund(states, refundTarget.id, lim.allowed[refundTarget.id] ?? 0, ctx, accounts);
    }
    if (calendarMonth === 2) pendingRefund = 0;

    if (!retired) {
      const growth = (1 + p.contributionGrowth) ** yearsElapsed;
      const requested: Record<string, number> = {};
      for (const a of accounts) requested[a.id] = a.monthlyContribution * growth;
      const lim = contributionLimits(states, accounts, requested, calendarYear);
      warn(lim.warnings);
      for (let i = 0; i < accounts.length; i++) {
        const a = accounts[i];
        const amt = lim.allowed[a.id] ?? 0;
        if (amt > 0) {
          states[i] = recordContribution(allocateContribution(states[i], a.holdings, amt, ctx), amt);
          yContrib += amt;
        }
        if (receivesEmployer(a)) {
          const emp = (salary * (a.employerContributionRate ?? 1 / 12)) / 12;
          if (emp > 0) {
            const next = allocateContribution(states[i], a.holdings, emp, ctx);
            states[i] = a.kind === 'dc_irp' ? { ...next, bucket2: next.bucket2 + emp } : next;
            yEmployer += emp;
          }
        }
      }
    }

    if (m === retM) {
      for (let i = 0; i < accounts.length; i++) {
        if (accounts[i].kind === 'isa' && (accountValue(states[i]) > 0 || states[i].isaTaxableIncome !== 0)) {
          matureIsa(i, ctx, m - states[i].isaStartMonth);
        }
      }
    }

    if (retired && (m === retM || calendarMonth === 1)) {
      // Months left in this calendar year, capped by the months left in the simulation (final partial year).
      const months = Math.min(13 - calendarMonth, totalMonths - m);
      const needNet = Math.max(0,
        (options.targetMonthlyWithdrawalReal - p.otherMonthlyIncomeReal) * months * priceIndexAt(m));
      const planAge = calendarYear >= pensionStartCalendarYear ? Math.max(age, p.pensionStartAge) : age;
      const r = planYearWithdrawal(states, accounts, needNet, {
        year: calendarYear, age: planAge, pensionStartAge: p.pensionStartAge, calendarYear,
        pensionStartCalendarYear, options, etfs,
      });
      states = r.states;
      withdrawals.push({ ...r.row, age });
      yTax += r.tax;
      cumulativeTax += r.tax;
      yWithdrawNet += needNet - r.row.shortfall;
      for (const src of r.row.sources) {
        if (src.tier === 'taxable_kr') yFinIncome += src.tax / TAX.krWithholding.value;
      }
    }

    for (let i = 0; i < states.length; i++) {
      const g = growAndDistribute(states[i], ctx);
      states[i] = g.s;
      yDistGross += g.distributionsGross;
      yTax += g.tax;
      cumulativeTax += g.tax;
      if (states[i].kind === 'taxable_kr') yFinIncome += g.taxableKrDistribution;
      if (states[i].kind === 'taxable_us') yFinIncome += g.distributionsGross;
    }

    for (let i = 0; i < accounts.length; i++) {
      if (accounts[i].kind !== 'isa') continue;
      const years = accounts[i].isaCycleYears;
      const cycle = years !== undefined ? years * 12 : TAX.isaMinHoldingMonths.value;
      const elapsed = m - states[i].isaStartMonth + 1;
      if (elapsed >= cycle) matureIsa(i, ctx, elapsed);
    }

    const isDecember = calendarMonth === 12;
    if (isDecember) {
      if (!retired && reg.overLimitPolicy === 'forceRebalance') {
        for (let i = 0; i < accounts.length; i++) {
          if (accounts[i].kind === 'dc_irp') states[i] = forceRebalance(states[i], accounts[i].holdings, ctx);
        }
      }
      for (let i = 0; i < states.length; i++) {
        if (states[i].kind !== 'taxable_us') continue;
        if (options.harvestUsGainsAnnually) states[i] = harvestUsGains(states[i]);
        const r = usYearEndTax(states[i]);
        states[i] = r.s;
        yTax += r.tax;
        cumulativeTax += r.tax;
      }
      // Pension tax credits need earned income (R13): only years with an accumulation month get ANY credit,
      // regular or ISA-conversion. In other years personal contributions (e.g. reinvested refunds) and matured ISA
      // conversions still land in the pension account, but as uncredited principal (bucket1), with no refund.
      // The call also resets the yearly counters.
      let credit;
      if (yHadAccumulation) {
        credit = yearEndTaxCredit(states, accounts, salary);
      } else {
        const uncredited = states.map((st) => (isPensionKind(st.kind)
          ? st.personalContribThisYear + st.isaConversionThisYear : 0));
        credit = yearEndTaxCredit(
          states.map((st) => ({ ...st, personalContribThisYear: 0, isaConversionThisYear: 0 })), accounts, salary,
        );
        credit = { ...credit, states: credit.states.map((st, i) => ({ ...st, bucket1: st.bucket1 + uncredited[i] })) };
      }
      states = credit.states;
      yRefund += credit.refund;
      cumulativeRefund += credit.refund;
      if (options.reinvestTaxRefund) pendingRefund += credit.refund;
      if (yFinIncome > TAX.financialIncomeThreshold.value) {
        warn([{
          code: 'FIN_INCOME_OVER_20M', year: calendarYear,
          message: `${calendarYear}년 금융소득(과세 분배·실현이익)이 2,000만 원을 넘어 종합과세 대상일 수 있습니다.`,
        }]);
      }
    }

    // Summaries describe the state at the END of month m (after its growth), so they are deflated by the price
    // index at m+1. atRetirement is the state at the START of retM (= end of retM-1) and uses priceIndexAt(retM).
    if (isDecember || m === totalMonths - 1) {
      const { value, afterTax } = liquidationTotal(age, m + 1);
      const byAccount: Record<string, number> = {};
      for (const st of states) byAccount[st.id] = accountValue(st);
      years.push({
        year: calendarYear, age: yStartAge, contributions: yContrib, employerContributions: yEmployer,
        distributionsGross: yDistGross, taxesPaid: yTax, taxCreditRefund: yRefund, withdrawalsNet: yWithdrawNet,
        endValue: value, priceIndex: priceIndexAt(m + 1), afterTaxValue: afterTax, afterTaxValueReal: afterTax / priceIndexAt(m + 1), byAccount,
      });
      yContrib = 0; yEmployer = 0; yDistGross = 0; yTax = 0; yRefund = 0; yWithdrawNet = 0; yFinIncome = 0;
    }
  }

  const end = liquidationTotal(p.endAge, totalMonths);
  const depletion = withdrawals.find((w) => w.shortfall > SHORTFALL_TOLERANCE);
  return {
    years, withdrawals,
    atRetirement: atRetirement ?? emptyResult([], []).atRetirement,
    lifetime: {
      totalTax: cumulativeTax, totalRefund: cumulativeRefund,
      endAfterTax: end.afterTax, endLiquidationTax: end.value - end.afterTax,
    },
    depletionAge: depletion ? depletion.age : null,
    warnings, errors: [],
  };
}

/**
 * Largest real monthly withdrawal (multiple of 10,000 won) with no depletion before endAge.
 * Bisection over [0, atRetirement.afterTaxReal / min(12, retired months) + otherMonthlyIncomeReal]. Returns 0 on invalid scenarios.
 */
export function solveMaxWithdrawal(s: Scenario, presets: Etf[]): number {
  const withTarget = (t: number): Scenario => ({ ...s, options: { ...s.options, targetMonthlyWithdrawalReal: t } });
  const probe = simulate(withTarget(0), presets);
  if (probe.errors.length > 0) return 0;
  const p = s.profile;
  const monthsRetired = Math.round((p.endAge - p.currentAge) * 12) - Math.round((p.retirementAge - p.currentAge) * 12);
  const upper = probe.atRetirement.afterTaxReal / Math.max(1, Math.min(12, monthsRetired))
    + Math.max(0, p.otherMonthlyIncomeReal);
  const ok = (k: number): boolean => simulate(withTarget(k * SOLVER_STEP), presets).depletionAge === null;
  let lo = 0;
  let hi = Math.ceil(upper / SOLVER_STEP);
  if (ok(hi)) return hi * SOLVER_STEP;
  while (hi - lo > 1) {
    const mid = Math.floor((lo + hi) / 2);
    if (ok(mid)) lo = mid; else hi = mid;
  }
  return lo * SOLVER_STEP;
}
