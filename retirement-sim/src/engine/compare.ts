import { simulate } from './simulate';
import type { Account, Etf, Scenario, SimulationResult } from './types';

const CONVERTED_KINDS: Account['kind'][] = ['isa', 'pension_savings', 'dc_irp'];

/**
 * Comparison scenario ②: every ISA/pension account becomes taxable_kr with the same id, label, holdings,
 * balances and personal contributions. A DC account keeps `subtype: 'DC'` and its employerContributionRate so
 * the simulation still pays the employer money into it. ISA/pension-only fields are dropped; no refund reinvest.
 * US-listed holdings are left as they are (canHold warnings only).
 */
export function toAllTaxable(s: Scenario): Scenario {
  const accounts = s.accounts.map((a): Account => {
    if (!CONVERTED_KINDS.includes(a.kind)) return a;
    const out: Account = {
      id: a.id, kind: 'taxable_kr', label: a.label, initialBalance: a.initialBalance,
      monthlyContribution: a.monthlyContribution, holdings: a.holdings.map((h) => ({ ...h })),
    };
    if (a.initialCostBasis !== undefined) out.initialCostBasis = a.initialCostBasis;
    if (a.kind === 'dc_irp' && a.subtype === 'DC') {
      out.subtype = 'DC';
      if (a.employerContributionRate !== undefined) out.employerContributionRate = a.employerContributionRate;
    }
    return out;
  });
  return { ...s, accounts, options: { ...s.options, reinvestTaxRefund: false } };
}

export function compareScenarios(s: Scenario, presets: Etf[]): {
  base: SimulationResult; allTaxable: SimulationResult; noReinvest: SimulationResult;
  taxAlphaAtRetirement: number; taxAlphaLifetime: number;
  taxAlphaAtRetirementReal: number; taxAlphaLifetimeReal: number;
} {
  const base = simulate(s, presets);
  const allTaxable = simulate(toAllTaxable(s), presets);
  const noReinvest = simulate({ ...s, options: { ...s.options, reinvestDistributions: false } }, presets);
  const A = base, B = allTaxable;
  const taxAlphaAtRetirement = (B.atRetirement.cumulativeTax + B.atRetirement.liquidationTax)
    - (A.atRetirement.cumulativeTax + A.atRetirement.liquidationTax) + A.atRetirement.cumulativeRefund;
  const taxAlphaLifetime = (B.lifetime.totalTax + B.lifetime.endLiquidationTax)
    - (A.lifetime.totalTax + A.lifetime.endLiquidationTax) + A.lifetime.totalRefund;
  const p = s.profile;
  const retPriceIndex = (1 + p.inflation) ** (Math.round((p.retirementAge - p.currentAge) * 12) / 12);
  const taxAlphaAtRetirementReal = taxAlphaAtRetirement / retPriceIndex;
  let taxAlphaLifetimeReal = 0;
  A.years.forEach((ya, i) => {
    const yb = B.years[i];
    if (yb) taxAlphaLifetimeReal += (yb.taxesPaid - ya.taxesPaid + ya.taxCreditRefund) / ya.priceIndex;
  });
  const endIndex = A.years.length > 0 ? A.years[A.years.length - 1].priceIndex : 1;
  taxAlphaLifetimeReal += (B.lifetime.endLiquidationTax - A.lifetime.endLiquidationTax) / endIndex;
  return {
    base, allTaxable, noReinvest, taxAlphaAtRetirement, taxAlphaLifetime,
    taxAlphaAtRetirementReal, taxAlphaLifetimeReal,
  };
}
