import { describe, expect, it } from 'vitest';
import { getRegulation } from '../../config/regulation';
import { compareScenarios, toAllTaxable } from '../compare';
import { buildEtfMap, simulate, solveMaxWithdrawal, validateScenario } from '../simulate';
import type { Account, Options, Profile, RegulationConfig, Scenario } from '../types';
import { cd, makeAccount, makeEtf } from './fixtures';

const zero = makeEtf({ id: 'zero', expectedReturn: 0, expectedYield: 0, totalFee: 0 });
const grow = makeEtf({ id: 'grow', expectedReturn: 0.1, expectedYield: 0, totalFee: 0 });
const safe0 = { ...cd, expectedReturn: 0, expectedYield: 0, totalFee: 0 };
const yielder = makeEtf({
  id: 'yielder', expectedReturn: 0.07, expectedYield: 0.04, totalFee: 0, distributionFreq: 'monthly',
});
const PRESETS = [zero, grow, safe0, yielder];

function scenario(
  o: { profile?: Partial<Profile>; options?: Partial<Options>; accounts: Account[] }
    & Partial<Omit<Scenario, 'profile' | 'options' | 'accounts'>>,
): Scenario {
  const { profile, options, accounts, ...rest } = o;
  return {
    schemaVersion: 1,
    profile: {
      currentAge: 60, retirementAge: 60, pensionStartAge: 65, endAge: 70, annualSalary: 50_000_000,
      salaryGrowth: 0, inflation: 0, contributionGrowth: 0, otherMonthlyIncomeReal: 0, startYear: 2027, startMonth: 1,
      ...profile,
    },
    accounts,
    options: {
      reinvestDistributions: true, reinvestTaxRefund: false, harvestUsGainsAnnually: false, lifeAnnuity: false,
      retirementIncomeTaxRate: 0.05, targetMonthlyWithdrawalReal: 0, showReal: false, ...options,
    },
    regulationId: 'current-2026-12', customRegulations: [], customEtfs: [], etfOverrides: {},
    ...rest,
  };
}

const taxable120 = (target: number) => scenario({
  options: { targetMonthlyWithdrawalReal: target },
  accounts: [makeAccount('taxable_kr', [{ etfId: 'zero', weight: 1 }], {
    id: 'tk', initialBalance: 120_000_000, monthlyContribution: 0,
  })],
});

const pensionYear = () => scenario({
  profile: { currentAge: 35, retirementAge: 36, endAge: 37 },
  options: { reinvestTaxRefund: true, refundTargetAccountId: 'ps' },
  accounts: [makeAccount('pension_savings', [{ etfId: 'zero', weight: 1 }], {
    id: 'ps', initialBalance: 0, monthlyContribution: 500_000,
  })],
});

describe('simulate', () => {
  it('1) zero return, 120M taxable: 1.0M/month lasts to 70, 1.1M depletes at 69', () => {
    const ok = simulate(taxable120(1_000_000), PRESETS);
    expect(ok.errors).toEqual([]);
    expect(ok.depletionAge).toBeNull();
    expect(ok.withdrawals).toHaveLength(10);
    const bad = simulate(taxable120(1_100_000), PRESETS);
    expect(bad.depletionAge).toBeCloseTo(69, 6);
  });

  it('2) solveMaxWithdrawal finds ~1,000,000', () => {
    expect(solveMaxWithdrawal(taxable120(0), PRESETS)).toBeCloseTo(1_000_000, -4);
  });

  it('3) pension 500k/month, salary 50M: refund 990,000 reinvested in February', () => {
    const r = simulate(pensionYear(), PRESETS);
    expect(r.errors).toEqual([]);
    expect(r.years[0].contributions).toBeCloseTo(6_000_000, 6);
    expect(r.years[0].taxCreditRefund).toBeCloseTo(990_000, 6);
    expect(r.atRetirement.cumulativeRefund).toBeCloseTo(990_000, 6);
    expect(r.atRetirement.value).toBeCloseTo(6_000_000, 6);
    // February of year 2 (already retired): refund bought into the pension account
    expect(r.years[1].byAccount.ps).toBeCloseTo(6_990_000, 6);
    expect(r.years[1].contributions).toBe(0);
  });

  it('3b) refund reinvest OFF: refund counted but not added to assets', () => {
    const s = pensionYear();
    const r = simulate({ ...s, options: { ...s.options, reinvestTaxRefund: false } }, PRESETS);
    expect(r.atRetirement.cumulativeRefund).toBeCloseTo(990_000, 6);
    expect(r.years[1].byAccount.ps).toBeCloseTo(6_000_000, 6);
  });

  it('4) compare: allTaxable has no refund; tax alpha = refund - pension liquidation tax', () => {
    const c = compareScenarios(pensionYear(), PRESETS);
    expect(c.allTaxable.atRetirement.cumulativeRefund).toBe(0);
    expect(c.allTaxable.lifetime.totalRefund).toBe(0);
    expect(c.base.atRetirement.cumulativeRefund).toBeCloseTo(990_000, 6);
    // Brief expected >= 990,000, but spec §5.5 subtracts the base liquidation tax (6M x 5.5% = 330,000)
    // and the taxable side pays nothing at zero return, so the alpha is 990,000 - 330,000.
    expect(c.base.atRetirement.liquidationTax).toBeCloseTo(330_000, 6);
    expect(c.taxAlphaAtRetirement).toBeCloseTo(660_000, 6);
    expect(c.taxAlphaAtRetirement).toBeGreaterThan(0);
  });

  it('4b) tax alpha real == nominal at 0 inflation, < nominal with inflation', () => {
    const c0 = compareScenarios(pensionYear(), PRESETS);
    expect(c0.taxAlphaAtRetirementReal).toBeCloseTo(c0.taxAlphaAtRetirement, 6);
    expect(c0.taxAlphaLifetimeReal).toBeCloseTo(c0.taxAlphaLifetime, 6);
    const s = pensionYear();
    const c = compareScenarios({ ...s, profile: { ...s.profile, inflation: 0.03 } }, PRESETS);
    expect(c.taxAlphaLifetime).toBeGreaterThan(0);
    expect(c.taxAlphaLifetimeReal).toBeGreaterThan(0);
    expect(c.taxAlphaLifetimeReal).toBeLessThan(c.taxAlphaLifetime);
    expect(c.taxAlphaAtRetirementReal).toBeLessThan(c.taxAlphaAtRetirement);
  });

  it('5) validateScenario: AGE_ORDER and PENSION_AGE', () => {
    const etfs = buildEtfMap(PRESETS, taxable120(0));
    const reg = getRegulation('current-2026-12', []);
    const s1 = scenario({ profile: { currentAge: 35, retirementAge: 30 }, accounts: [] });
    expect(validateScenario(s1, etfs, reg).errors[0].code).toBe('AGE_ORDER');
    const s2 = scenario({ profile: { endAge: 60 }, accounts: [] });
    expect(validateScenario(s2, etfs, reg).errors[0].code).toBe('AGE_ORDER');
    const s3 = scenario({ profile: { currentAge: 35, retirementAge: 60, pensionStartAge: 50, endAge: 95 }, accounts: [] });
    expect(validateScenario(s3, etfs, reg).errors[0].code).toBe('PENSION_AGE');
  });

  it('5b) R1: retirementAge == currentAge is valid; withdrawals start at month 0', () => {
    const s = taxable120(1_000_000);
    const etfs = buildEtfMap(PRESETS, s);
    expect(validateScenario(s, etfs, getRegulation(s.regulationId, [])).errors).toEqual([]);
    const r = simulate(s, PRESETS);
    expect(r.withdrawals[0].age).toBe(60);
    expect(r.withdrawals[0].needNet).toBeCloseTo(12_000_000, 6);
    expect(r.atRetirement.value).toBeCloseTo(120_000_000, 6);
  });

  it('5c) UNKNOWN_REF errors for missing refund / ISA maturity targets', () => {
    const s = scenario({
      options: { reinvestTaxRefund: true, refundTargetAccountId: 'nope' },
      accounts: [makeAccount('isa', [{ etfId: 'zero', weight: 1 }], { id: 'isa', isaMaturityTargetId: 'ghost' })],
    });
    const v = validateScenario(s, buildEtfMap(PRESETS, s), getRegulation(s.regulationId, []));
    expect(v.errors.filter((e) => e.code === 'UNKNOWN_REF')).toHaveLength(2);
  });

  it('6) unknown ETF id -> UNKNOWN_ETF warning, simulate does not throw, money stays as cash', () => {
    const s = scenario({
      accounts: [makeAccount('taxable_kr', [{ etfId: 'ghost', weight: 1 }], {
        id: 'tk', initialBalance: 10_000_000, monthlyContribution: 0,
      })],
    });
    const v = validateScenario(s, buildEtfMap(PRESETS, s), getRegulation(s.regulationId, []));
    expect(v.warnings.some((w) => w.code === 'UNKNOWN_ETF')).toBe(true);
    const r = simulate(s, PRESETS);
    expect(r.errors).toEqual([]);
    expect(r.warnings.filter((w) => w.code === 'UNKNOWN_ETF')).toHaveLength(1);
    expect(r.years[0].endValue).toBeCloseTo(10_000_000, 6);
  });

  it('7) errors -> years [] and errors filled', () => {
    const r = simulate(scenario({ profile: { currentAge: 35, retirementAge: 30 }, accounts: [] }), PRESETS);
    expect(r.years).toEqual([]);
    expect(r.withdrawals).toEqual([]);
    expect(r.errors.length).toBeGreaterThan(0);
    expect(r.depletionAge).toBeNull();
  });

  it('8) deterministic', () => {
    const s = scenario({
      profile: { currentAge: 35, retirementAge: 60, endAge: 95, inflation: 0.02, salaryGrowth: 0.03, contributionGrowth: 0.02 },
      options: { reinvestTaxRefund: true, refundTargetAccountId: 'ps', targetMonthlyWithdrawalReal: 3_000_000 },
      accounts: [
        makeAccount('pension_savings', [{ etfId: 'yielder', weight: 1 }], { id: 'ps' }),
        makeAccount('taxable_kr', [{ etfId: 'grow', weight: 1 }], { id: 'tk' }),
      ],
    });
    expect(simulate(s, PRESETS)).toEqual(simulate(s, PRESETS));
  });

  it('9) noReinvest: base value at retirement exceeds no-reinvest value', () => {
    const s = scenario({
      profile: { currentAge: 40, retirementAge: 50, endAge: 60 },
      accounts: [makeAccount('taxable_kr', [{ etfId: 'yielder', weight: 1 }], { id: 'tk' })],
    });
    const c = compareScenarios(s, PRESETS);
    expect(c.base.atRetirement.value).toBeGreaterThan(c.noReinvest.atRetirement.value);
  });
});

describe('ISA maturity inside simulate', () => {
  it('toPension: settles, transfers to pension, refund includes conversion credit', () => {
    const s = scenario({
      profile: { currentAge: 40, retirementAge: 45, endAge: 46 },
      accounts: [
        makeAccount('isa', [{ etfId: 'zero', weight: 1 }], {
          id: 'isa', initialBalance: 10_000_000, monthlyContribution: 0, isaElapsedMonths: 35,
          isaMaturityAction: 'toPension', isaMaturityTargetId: 'ps',
        }),
        makeAccount('pension_savings', [{ etfId: 'zero', weight: 1 }], { id: 'ps', initialBalance: 0, monthlyContribution: 0 }),
      ],
    });
    const r = simulate(s, PRESETS);
    expect(r.errors).toEqual([]);
    expect(r.years[0].byAccount.isa).toBeCloseTo(0, 6);
    expect(r.years[0].byAccount.ps).toBeCloseTo(10_000_000, 6);
    // creditBase = min(10M conversion, 9M + min(10% x 10M, 3M)) = 10M -> 10M x 16.5%
    expect(r.years[0].taxCreditRefund).toBeCloseTo(1_650_000, 6);
    expect(r.years[1].taxCreditRefund).toBe(0);
  });

  it('missing maturity target: proceeds stay in ISA, UNKNOWN_REF warning', () => {
    const s = scenario({
      profile: { currentAge: 40, retirementAge: 45, endAge: 46 },
      accounts: [makeAccount('isa', [{ etfId: 'zero', weight: 1 }], {
        id: 'isa', initialBalance: 10_000_000, monthlyContribution: 0, isaElapsedMonths: 35,
      })],
    });
    const r = simulate(s, PRESETS);
    expect(r.errors).toEqual([]);
    expect(r.years[0].byAccount.isa).toBeCloseTo(10_000_000, 6);
    expect(r.warnings.some((w) => w.code === 'UNKNOWN_REF' && w.accountId === 'isa')).toBe(true);
  });
});

describe('forceRebalance policy', () => {
  const forceReg: RegulationConfig = {
    ...getRegulation('current-2026-12', []), id: 'force', overLimitPolicy: 'forceRebalance',
  };
  const s = (regulationId: string) => scenario({
    profile: { currentAge: 40, retirementAge: 50, endAge: 52 },
    customRegulations: [forceReg],
    regulationId,
    accounts: [
      makeAccount('dc_irp', [{ etfId: 'grow', weight: 0.9 }, { etfId: cd.id, weight: 0.1 }], {
        id: 'irp', subtype: 'IRP', initialBalance: 10_000_000, monthlyContribution: 0,
      }),
      makeAccount('taxable_kr', [{ etfId: 'grow', weight: 0.9 }, { etfId: cd.id, weight: 0.1 }], {
        id: 'tk', initialBalance: 10_000_000, monthlyContribution: 0,
      }),
    ],
  });

  it('only moves dc_irp risky share down under forceRebalance', () => {
    const block = simulate(s('current-2026-12'), PRESETS);
    const force = simulate(s('force'), PRESETS);
    expect(force.years[0].byAccount.irp).toBeCloseTo(block.years[0].byAccount.irp, 6);
    expect(force.years[1].byAccount.irp).toBeLessThan(block.years[1].byAccount.irp - 1);
    expect(force.years[1].byAccount.tk).toBeCloseTo(block.years[1].byAccount.tk, 6);
  });
});

describe('toAllTaxable', () => {
  it('converts tax-advantaged accounts to taxable_kr, keeps DC employer setup, drops refunds', () => {
    const s = scenario({
      options: { reinvestTaxRefund: true, refundTargetAccountId: 'ps' },
      accounts: [
        makeAccount('isa', [{ etfId: 'zero', weight: 1 }], { id: 'isa', isaElapsedMonths: 10, isaMaturityTargetId: 'ps' }),
        makeAccount('pension_savings', [{ etfId: 'zero', weight: 1 }], { id: 'ps', initialBucket1: 5 }),
        makeAccount('dc_irp', [{ etfId: 'zero', weight: 1 }], { id: 'dc', subtype: 'DC', employerContributionRate: 0.1 }),
      ],
    });
    const t = toAllTaxable(s);
    expect(t.accounts.map((a) => a.kind)).toEqual(['taxable_kr', 'taxable_kr', 'taxable_kr']);
    expect(t.accounts[0].isaElapsedMonths).toBeUndefined();
    expect(t.accounts[0].isaMaturityTargetId).toBeUndefined();
    expect(t.accounts[1].initialBucket1).toBeUndefined();
    expect(t.accounts[2]).toMatchObject({ id: 'dc', subtype: 'DC', employerContributionRate: 0.1 });
    expect(t.options.reinvestTaxRefund).toBe(false);
  });

  it('DC employer contributions are still paid into the converted account', () => {
    const s = scenario({
      profile: { currentAge: 40, retirementAge: 41, endAge: 42, annualSalary: 60_000_000 },
      accounts: [makeAccount('dc_irp', [{ etfId: 'zero', weight: 1 }], {
        id: 'dc', subtype: 'DC', initialBalance: 0, monthlyContribution: 0,
      })],
    });
    const base = simulate(s, PRESETS);
    const all = simulate(toAllTaxable(s), PRESETS);
    expect(base.years[0].employerContributions).toBeCloseTo(5_000_000, 6);
    expect(all.years[0].employerContributions).toBeCloseTo(5_000_000, 6);
    expect(all.years[0].byAccount.dc).toBeCloseTo(5_000_000, 6);
  });
});

describe('performance', () => {
  it('default-sized scenario simulates fast and solves quickly', () => {
    const s = scenario({
      profile: { currentAge: 35, retirementAge: 60, pensionStartAge: 60, endAge: 95, inflation: 0.025 },
      options: { reinvestTaxRefund: true, refundTargetAccountId: 'ps', targetMonthlyWithdrawalReal: 3_000_000 },
      accounts: [
        makeAccount('taxable_kr', [{ etfId: 'yielder', weight: 1 }], { id: 'tk' }),
        makeAccount('isa', [{ etfId: 'grow', weight: 1 }], { id: 'isa', isaMaturityAction: 'toPension', isaMaturityTargetId: 'ps' }),
        makeAccount('pension_savings', [{ etfId: 'yielder', weight: 0.5 }, { etfId: 'grow', weight: 0.5 }], { id: 'ps' }),
        makeAccount('dc_irp', [{ etfId: 'grow', weight: 0.7 }, { etfId: cd.id, weight: 0.3 }], { id: 'dc', subtype: 'DC' }),
        makeAccount('dc_irp', [{ etfId: 'grow', weight: 0.7 }, { etfId: cd.id, weight: 0.3 }], { id: 'irp', subtype: 'IRP' }),
      ],
    });
    const t0 = performance.now();
    const r = simulate(s, PRESETS);
    const t1 = performance.now();
    const max = solveMaxWithdrawal(s, PRESETS);
    const t2 = performance.now();
    expect(r.years).toHaveLength(60);
    expect(max).toBeGreaterThan(0);
    expect(t1 - t0).toBeLessThan(1500);
    expect(t2 - t1).toBeLessThan(5000);
  });
});

describe('review fixes', () => {
  it('I1) no tax credit in years without accumulation months (reinvested refunds go to bucket1)', () => {
    const s = pensionYear();
    const r = simulate({ ...s, profile: { ...s.profile, endAge: 40 } }, PRESETS);
    expect(r.years[0].taxCreditRefund).toBeCloseTo(990_000, 6);
    for (const y of r.years.slice(1)) expect(y.taxCreditRefund).toBe(0);
    expect(r.lifetime.totalRefund).toBeCloseTo(990_000, 6);
  });

  it('I1b) R13: a 12-month ISA settled at retirement is 중도해지 -> no credit, money enters pension as bucket1', () => {
    const s = scenario({
      profile: { currentAge: 44, retirementAge: 45, endAge: 47 },
      accounts: [
        makeAccount('isa', [{ etfId: 'zero', weight: 1 }], {
          id: 'isa', initialBalance: 10_000_000, monthlyContribution: 0, isaElapsedMonths: 0,
          isaMaturityAction: 'toPension', isaMaturityTargetId: 'ps',
        }),
        makeAccount('pension_savings', [{ etfId: 'zero', weight: 1 }], { id: 'ps', initialBalance: 0, monthlyContribution: 0 }),
      ],
    });
    const r = simulate(s, PRESETS);
    // retirement at m=12 (January 2028): only 12 months elapsed -> early termination, no conversion credit.
    for (const y of r.years) expect(y.taxCreditRefund).toBe(0);
    expect(r.years[1].byAccount.ps).toBeCloseTo(10_000_000, 6);
    // uncredited principal (bucket1) is tax-free on liquidation (b3 would be taxed at 5.5%)
    expect(r.lifetime.endAfterTax).toBeCloseTo(10_000_000, 6);
  });

  it('M2) fractional ages that leave no retirement month -> AGE_ORDER', () => {
    const s = scenario({ profile: { currentAge: 60, retirementAge: 69.97, endAge: 70 }, accounts: [] });
    const v = validateScenario(s, buildEtfMap(PRESETS, s), getRegulation(s.regulationId, []));
    expect(v.errors.map((e) => e.code)).toContain('AGE_ORDER');
    expect(simulate(s, PRESETS).years).toEqual([]);
  });

  it('M3) solver handles retirements shorter than a year', () => {
    const s = scenario({
      profile: { currentAge: 60, retirementAge: 60, endAge: 60.5 },
      accounts: [makeAccount('taxable_kr', [{ etfId: 'zero', weight: 1 }], {
        id: 'tk', initialBalance: 6_000_000, monthlyContribution: 0,
      })],
    });
    expect(solveMaxWithdrawal(s, PRESETS)).toBeCloseTo(1_000_000, -4);
  });

  it('M4) YearSummary real value deflated by end-of-month price index', () => {
    const s = scenario({
      profile: { currentAge: 40, retirementAge: 50, endAge: 51, inflation: 0.12 },
      accounts: [makeAccount('taxable_kr', [{ etfId: 'zero', weight: 1 }], {
        id: 'tk', initialBalance: 10_000_000, monthlyContribution: 0,
      })],
    });
    expect(simulate(s, PRESETS).years[0].afterTaxValueReal).toBeCloseTo(10_000_000 / 1.12, 4);
  });
});

describe('R13: ISA settlement at retirement', () => {
  const isaPs = (over: Partial<Account>, profile: Partial<Profile>, isaEtf = 'grow') => scenario({
    profile,
    accounts: [
      makeAccount('isa', [{ etfId: isaEtf, weight: 1 }], {
        id: 'isa', initialBalance: 10_000_000, monthlyContribution: 0, isaElapsedMonths: 0,
        isaMaturityAction: 'toPension', isaMaturityTargetId: 'ps', ...over,
      }),
      makeAccount('pension_savings', [{ etfId: 'zero', weight: 1 }], { id: 'ps', initialBalance: 0, monthlyContribution: 0 }),
    ],
  });

  it('12-month ISA settled at retirement: 15.4% on income, no allowance, no refund, bucket1', () => {
    const r = simulate(isaPs({}, { currentAge: 44, retirementAge: 45, endAge: 47 }), PRESETS);
    expect(r.errors).toEqual([]);
    // 10M grows 10%/yr for 12 months -> 11M, taxable income 1M (< 2M allowance, but 중도해지 has none)
    expect(r.years[1].taxesPaid).toBeCloseTo(154_000, 0);
    expect(r.years[1].byAccount.ps).toBeCloseTo(10_846_000, 0);
    expect(r.lifetime.totalRefund).toBe(0);
    expect(r.lifetime.endAfterTax).toBeCloseTo(10_846_000, 0);
  });

  it('early settlement mid-year in an accumulation year still earns no credit (not a conversion)', () => {
    const r = simulate(isaPs({}, { currentAge: 44, retirementAge: 44.5, endAge: 46 }), PRESETS);
    const value = 10_000_000 * 1.1 ** 0.5;
    const tax = (value - 10_000_000) * 0.154;
    expect(r.years[0].taxesPaid).toBeCloseTo(tax, 0);
    expect(r.lifetime.totalRefund).toBe(0);
    expect(r.lifetime.endAfterTax).toBeCloseTo(value - tax, 0);
  });

  it('early settlement toTaxable: after-tax money moves, 15.4% tax', () => {
    const s = scenario({
      profile: { currentAge: 44, retirementAge: 45, endAge: 46 },
      accounts: [
        makeAccount('isa', [{ etfId: 'grow', weight: 1 }], {
          id: 'isa', initialBalance: 10_000_000, monthlyContribution: 0, isaElapsedMonths: 0,
          isaMaturityAction: 'toTaxable', isaMaturityTargetId: 'tk',
        }),
        makeAccount('taxable_kr', [{ etfId: 'zero', weight: 1 }], { id: 'tk', initialBalance: 0, monthlyContribution: 0 }),
      ],
    });
    const r = simulate(s, PRESETS);
    expect(r.years[1].taxesPaid).toBeCloseTo(154_000, 0);
    expect(r.years[1].byAccount.tk).toBeCloseTo(10_846_000, 0);
  });

  it('full 36-month maturity in a year without earned income: conversion transfers, no refund, bucket1', () => {
    const r = simulate(isaPs({ isaElapsedMonths: 36 }, { currentAge: 44, retirementAge: 44, endAge: 46 }, 'zero'), PRESETS);
    expect(r.errors).toEqual([]);
    expect(r.years[0].byAccount.ps).toBeCloseTo(10_000_000, 6);
    expect(r.lifetime.totalRefund).toBe(0);
    expect(r.lifetime.endAfterTax).toBeCloseTo(10_000_000, 6);
  });

  it('liquidation value of an ISA before 3 years uses the 중도해지 rate', () => {
    const r = simulate(isaPs({}, { currentAge: 44, retirementAge: 46, endAge: 47 }), PRESETS);
    // end of 2027: 12 months elapsed, income 1M -> afterTax = 11M - 154k (+ empty ps)
    expect(r.years[0].afterTaxValue).toBeCloseTo(11_000_000 - 154_000, 0);
  });
});

describe('ISA maturity target kind (minor 5)', () => {
  it('toPension into a non-pension account -> INVALID_ISA_TARGET error', () => {
    const s = scenario({
      profile: { currentAge: 40, retirementAge: 45, endAge: 46 },
      accounts: [
        makeAccount('isa', [{ etfId: 'zero', weight: 1 }], {
          id: 'isa', isaMaturityAction: 'toPension', isaMaturityTargetId: 'tk',
        }),
        makeAccount('taxable_kr', [{ etfId: 'zero', weight: 1 }], { id: 'tk' }),
      ],
    });
    const r = simulate(s, PRESETS);
    expect(r.errors.map((e) => e.code)).toContain('INVALID_ISA_TARGET');
    expect(r.years).toEqual([]);
  });

  it.each([['toTaxable' as const], [undefined]])('action %s into a pension account: warning, no credit, bucket1', (action) => {
    const s = scenario({
      profile: { currentAge: 40, retirementAge: 45, endAge: 46 },
      accounts: [
        makeAccount('isa', [{ etfId: 'zero', weight: 1 }], {
          id: 'isa', initialBalance: 10_000_000, monthlyContribution: 0, isaElapsedMonths: 35,
          isaMaturityAction: action, isaMaturityTargetId: 'ps',
        }),
        makeAccount('pension_savings', [{ etfId: 'zero', weight: 1 }], { id: 'ps', initialBalance: 0, monthlyContribution: 0 }),
      ],
    });
    const r = simulate(s, PRESETS);
    expect(r.errors).toEqual([]);
    expect(r.warnings.some((w) => w.code === 'INVALID_ISA_TARGET' && w.accountId === 'isa')).toBe(true);
    expect(r.years[0].byAccount.ps).toBeCloseTo(10_000_000, 6);
    expect(r.lifetime.totalRefund).toBe(0);
    expect(r.lifetime.endAfterTax).toBeCloseTo(10_000_000, 6);
  });
});

describe('input bounds (unbounded scenarios must not hang)', () => {
  const base = () => scenario({
    accounts: [makeAccount('taxable_kr', [{ etfId: 'zero', weight: 1 }], { id: 'tk' })],
  });
  const codes = (s: Scenario) => validateScenario(s, buildEtfMap(PRESETS, s), getRegulation(s.regulationId, [])).errors.map((e) => e.code);

  it('endAge 1e7 -> OUT_OF_RANGE; simulate/compare/solve return immediately', () => {
    const s = { ...base(), profile: { ...base().profile, endAge: 1e7 } };
    expect(codes(s)).toContain('OUT_OF_RANGE');
    const t0 = performance.now();
    const r = simulate(s, PRESETS);
    const c = compareScenarios(s, PRESETS);
    const max = solveMaxWithdrawal(s, PRESETS);
    expect(performance.now() - t0).toBeLessThan(200);
    expect(r.years).toEqual([]);
    expect(r.errors.map((e) => e.code)).toContain('OUT_OF_RANGE');
    expect(c.base.years).toEqual([]);
    expect(max).toBe(0);
  });

  it.each([
    ['currentAge -1', (s: Scenario) => ({ ...s, profile: { ...s.profile, currentAge: -1 } })],
    ['endAge 121', (s: Scenario) => ({ ...s, profile: { ...s.profile, endAge: 121 } })],
    ['pensionStartAge 130', (s: Scenario) => ({ ...s, profile: { ...s.profile, pensionStartAge: 130 } })],
    ['inflation 2', (s: Scenario) => ({ ...s, profile: { ...s.profile, inflation: 2 } })],
    ['salaryGrowth NaN', (s: Scenario) => ({ ...s, profile: { ...s.profile, salaryGrowth: Number.NaN } })],
    ['salary negative', (s: Scenario) => ({ ...s, profile: { ...s.profile, annualSalary: -1 } })],
    ['startMonth 13', (s: Scenario) => ({ ...s, profile: { ...s.profile, startMonth: 13 } })],
    ['withdrawal Infinity', (s: Scenario) => ({ ...s, options: { ...s.options, targetMonthlyWithdrawalReal: Infinity } })],
    ['weight 1.5', (s: Scenario) => ({ ...s, accounts: [{ ...s.accounts[0], holdings: [{ etfId: 'zero', weight: 1.5 }] }] })],
    ['negative balance', (s: Scenario) => ({ ...s, accounts: [{ ...s.accounts[0], initialBalance: -5 }] })],
    ['isaCycleYears 2', (s: Scenario) => ({ ...s, accounts: [makeAccount('isa', [], { id: 'i', isaCycleYears: 2 })] })],
    ['isaCycleYears 11', (s: Scenario) => ({ ...s, accounts: [makeAccount('isa', [], { id: 'i', isaCycleYears: 11 })] })],
    ['etf return 5', (s: Scenario) => ({ ...s, etfOverrides: { zero: { expectedReturn: 5 } } })],
    ['etf fee -0.1', (s: Scenario) => ({ ...s, etfOverrides: { zero: { totalFee: -0.1 } } })],
  ])('%s -> OUT_OF_RANGE', (_n, f) => {
    expect(codes(f(base()))).toContain('OUT_OF_RANGE');
  });

  it('the default-like base scenario stays valid', () => {
    expect(codes(base())).toEqual([]);
  });
});
