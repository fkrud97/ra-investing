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
