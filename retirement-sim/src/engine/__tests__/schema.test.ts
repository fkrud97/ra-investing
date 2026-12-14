import { describe, expect, it } from 'vitest';
import { parseScenario, EtfSchema } from '../schema';
import type { Etf, Scenario } from '../types';

const etf: Etf = {
  id: 'kodex-cd-rate-active', name: 'KODEX CD금리액티브', ticker: '459580', listing: 'KR', category: '금리형',
  pensionClass: 'safe', equityRatio: 0, taxableGainRatio: 1, allowedAccounts: ['taxable_kr', 'isa', 'pension_savings', 'dc_irp'],
  isTR: true, distributionFreq: 'none', taxFreeRatio: 0, expectedReturn: 0.03, expectedYield: 0, totalFee: 0.0002,
  isLeveraged: false, derivativeRiskOver40: false, isTDF: false, asOf: '2026-12-13', verified: false, sources: ['test'],
};

function makeScenario(): Scenario {
  return {
    schemaVersion: 1,
    profile: { currentAge: 35, retirementAge: 60, pensionStartAge: 60, endAge: 95, annualSalary: 60_000_000, salaryGrowth: 0.03,
      inflation: 0.025, contributionGrowth: 0.03, otherMonthlyIncomeReal: 0, startYear: 2027, startMonth: 1 },
    accounts: [{ id: 'a1', kind: 'isa', label: 'ISA', isaType: 'general', initialBalance: 0, monthlyContribution: 500_000,
      holdings: [{ etfId: etf.id, weight: 1 }] }],
    options: { reinvestDistributions: true, reinvestTaxRefund: true, harvestUsGainsAnnually: false, lifeAnnuity: false,
      retirementIncomeTaxRate: 0, targetMonthlyWithdrawalReal: 2_000_000, showReal: true },
    regulationId: 'current-2026-12', customRegulations: [], customEtfs: [etf], etfOverrides: { [etf.id]: { name: 'x' } },
  };
}

describe('schema', () => {
  it('profile.birthDate is optional: old saves without it load, YYYY-MM-DD round-trips, other formats are rejected', () => {
    const s = makeScenario();
    expect(parseScenario(JSON.parse(JSON.stringify(s))).ok).toBe(true);
    const withBirth = { ...s, profile: { ...s.profile, birthDate: '1991-06-15' } };
    expect(parseScenario(JSON.parse(JSON.stringify(withBirth)))).toEqual({ ok: true, scenario: withBirth });
    expect(parseScenario({ ...s, profile: { ...s.profile, birthDate: '1991/06/15' } }).ok).toBe(false);
    expect(parseScenario({ ...s, profile: { ...s.profile, birthDate: '1991/06/15' } }, { bounds: false }).ok).toBe(false);
  });
  it('round-trips a scenario', () => {
    const s = makeScenario();
    expect(parseScenario(JSON.parse(JSON.stringify(s)))).toEqual({ ok: true, scenario: s });
  });
  it('rejects wrong schemaVersion', () => {
    const r = parseScenario({ schemaVersion: 2 });
    expect(r.ok).toBe(false);
    if (!r.ok) expect(r.error.length).toBeGreaterThan(0);
  });
  it('rejects unknown account kind', () => {
    const s = makeScenario();
    expect(parseScenario({ ...s, accounts: [{ ...s.accounts[0], kind: 'db' }] }).ok).toBe(false);
  });
  it('rejects non-objects', () => {
    expect(parseScenario(null).ok).toBe(false);
    expect(parseScenario('x').ok).toBe(false);
  });
  it('validates Etf', () => {
    expect(EtfSchema.safeParse(etf).success).toBe(true);
    expect(EtfSchema.safeParse({ ...etf, category: '기타' }).success).toBe(false);
  });
});

describe('schema bounds (Import rejects scenarios that would hang the app)', () => {
  const bad = (f: (s: Scenario) => unknown) => parseScenario(JSON.parse(JSON.stringify(f(makeScenario()))));
  it('rejects endAge 1e7 with a path in the message', () => {
    const r = bad((s) => ({ ...s, profile: { ...s.profile, endAge: 1e7 } }));
    expect(r.ok).toBe(false);
    if (!r.ok) expect(r.error).toContain('profile.endAge');
  });
  it.each([
    ['currentAge', (s: Scenario) => ({ ...s, profile: { ...s.profile, currentAge: -3 } })],
    ['inflation', (s: Scenario) => ({ ...s, profile: { ...s.profile, inflation: 3 } })],
    ['startMonth', (s: Scenario) => ({ ...s, profile: { ...s.profile, startMonth: 0 } })],
    ['weight', (s: Scenario) => ({ ...s, accounts: [{ ...s.accounts[0], holdings: [{ etfId: 'x', weight: 2 }] }] })],
    ['balance', (s: Scenario) => ({ ...s, accounts: [{ ...s.accounts[0], initialBalance: -1 }] })],
    ['isaCycleYears', (s: Scenario) => ({ ...s, accounts: [{ ...s.accounts[0], isaCycleYears: 1 }] })],
    ['etf fee', (s: Scenario) => ({ ...s, customEtfs: [{ ...s.customEtfs[0], totalFee: 2 }] })],
    ['override return', (s: Scenario) => ({ ...s, etfOverrides: { a: { expectedReturn: -0.9 } } })],
    ['withdrawal', (s: Scenario) => ({ ...s, options: { ...s.options, targetMonthlyWithdrawalReal: -1 } })],
  ])('rejects out-of-range %s', (_n, f) => {
    expect(bad(f).ok).toBe(false);
  });
});
