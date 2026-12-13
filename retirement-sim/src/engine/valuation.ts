import { TAX } from '../config/taxRules';
import { accountValue, type AccountState } from './state';
import { isaEarlyTerminationTax, isaSettlementTax, pensionAgeRate, retirementIncomeReduction, usCapitalGainsTax } from './tax';
import type { Options } from './types';

export const isPensionKind = (kind: AccountState['kind']): boolean => kind === 'pension_savings' || kind === 'dc_irp';

/**
 * Split a pension account's value into ① tax-exempt principal, ② deferred retirement income, ③ the rest.
 * If the value fell below b1+b2 (losses), b1 and b2 shrink proportionally and b3 is 0. Never negative.
 */
export function pensionBuckets(s: AccountState): { b1: number; b2: number; b3: number } {
  const value = Math.max(0, accountValue(s));
  const b1 = Math.max(0, s.bucket1);
  const b2 = Math.max(0, s.bucket2);
  const principal = b1 + b2;
  if (principal <= 0) return { b1: 0, b2: 0, b3: value };
  if (value < principal) {
    const f = value / principal;
    return { b1: b1 * f, b2: b2 * f, b3: 0 };
  }
  return { b1, b2, b3: value - principal };
}

/**
 * After-tax value if the account were liquidated now (pension accounts: valued at first-pension-year rates).
 * ISA uses the general-type exemption unless `isaType` is given. With `isaElapsedMonths` below the 3-year minimum
 * holding period the ISA is valued as an early termination (중도해지, 15.4% on its income, R13).
 */
export function liquidationValue(
  s: AccountState,
  ctx: {
    age: number; pensionStartAge: number; options: Options; isaType?: 'general' | 'seomin'; isaElapsedMonths?: number;
  },
): number {
  const value = accountValue(s);
  switch (s.kind) {
    case 'taxable_kr':
      return value - TAX.krWithholding.value * s.holdings.reduce((t, h) => t + Math.max(0, h.deferredTaxable), 0);
    case 'taxable_us': {
      const unrealized = s.holdings.reduce((t, h) => t + (h.value - h.costBasis), 0);
      return value - usCapitalGainsTax(unrealized);
    }
    case 'isa':
      if (ctx.isaElapsedMonths !== undefined && ctx.isaElapsedMonths < TAX.isaMinHoldingMonths.value) {
        return value - isaEarlyTerminationTax(s.isaTaxableIncome);
      }
      return value - isaSettlementTax(Math.max(0, s.isaTaxableIncome), ctx.isaType ?? 'general');
    case 'pension_savings':
    case 'dc_irp': {
      const { b1, b2, b3 } = pensionBuckets(s);
      const b2Rate = ctx.options.retirementIncomeTaxRate * retirementIncomeReduction(1);
      const b3Rate = pensionAgeRate(Math.max(ctx.age, ctx.pensionStartAge), ctx.options.lifeAnnuity);
      return b1 + b2 * (1 - b2Rate) + b3 * (1 - b3Rate);
    }
  }
}
