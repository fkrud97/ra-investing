import { REGULATION_PRESETS } from '../../config/regulation';
import { growAndDistribute, type MonthCtx } from '../accumulate';
import type { AccountState } from '../state';
import type { Account, Etf, HoldingTarget, Options } from '../types';

export function makeEtf(overrides: Partial<Etf> = {}): Etf {
  return {
    id: 'test-etf',
    name: '테스트 ETF',
    ticker: '000000',
    listing: 'KR',
    category: '국내주식',
    pensionClass: 'risky',
    equityRatio: 1,
    taxableGainRatio: 1,
    allowedAccounts: ['taxable_kr', 'taxable_us', 'isa', 'pension_savings', 'dc_irp'],
    isTR: false,
    distributionFreq: 'none',
    taxFreeRatio: 0,
    expectedReturn: 0.07,
    expectedYield: 0.01,
    totalFee: 0.003,
    isLeveraged: false,
    derivativeRiskOver40: false,
    isTDF: false,
    asOf: '2026-12-13',
    verified: true,
    sources: [],
    ...overrides,
  };
}

export const nasdaq = makeEtf({ id: 'nasdaq', name: '나스닥100', category: '국내상장해외주식' });
export const bondmix50 = makeEtf({ id: 'bondmix50', category: '채권혼합', pensionClass: 'safe', equityRatio: 0.5 });
export const bondmix51 = makeEtf({ id: 'bondmix51', category: '채권혼합', pensionClass: 'safe', equityRatio: 0.51 });
export const tdf = makeEtf({ id: 'tdf', category: 'TDF', pensionClass: 'risky', equityRatio: 0.6, isTDF: true });
export const cd = makeEtf({ id: 'kodex-cd-rate-active', category: '금리형', pensionClass: 'safe', equityRatio: 0 });
export const voo = makeEtf({
  id: 'voo', listing: 'US', category: '해외직투', allowedAccounts: ['taxable_us'],
});
export const lev = makeEtf({ id: 'lev', isLeveraged: true });

export const etfMap = (...etfs: Etf[]): Map<string, Etf> => new Map(etfs.map((e) => [e.id, e]));

export function makeAccount(kind: Account['kind'], holdings: HoldingTarget[], overrides: Partial<Account> = {}): Account {
  return {
    id: `${kind}-1`, kind, label: kind, initialBalance: 10_000_000, monthlyContribution: 500_000, holdings, ...overrides,
  };
}

export const REG = REGULATION_PRESETS[0];

export function makeCtx(etfs: Etf[], overrides: Partial<MonthCtx> = {}, opts: Partial<Options> = {}): MonthCtx {
  return {
    monthIndex: 0, calendarYear: 2027, calendarMonth: 1, age: 40, etfs: etfMap(...etfs), reg: REG,
    options: {
      reinvestDistributions: true, reinvestTaxRefund: false, harvestUsGainsAnnually: false, lifeAnnuity: false,
      retirementIncomeTaxRate: 0.05, targetMonthlyWithdrawalReal: 0, showReal: false, ...opts,
    },
    ...overrides,
  };
}

export function runMonths(s: AccountState, n: number, ctx: MonthCtx): AccountState {
  let cur = s;
  for (let i = 0; i < n; i++) {
    cur = growAndDistribute(cur, { ...ctx, monthIndex: i, calendarMonth: (i % 12) + 1 }).s;
  }
  return cur;
}
