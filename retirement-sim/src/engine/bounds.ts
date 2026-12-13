import { TAX } from '../config/taxRules';

/**
 * Input sanity bounds (not tax rules): shared by the zod schema (Import / LocalStorage load) and validateScenario,
 * so an absurd scenario (e.g. endAge 1e7) is rejected before the month loop instead of hanging the app.
 */
export const INPUT_BOUNDS = {
  age: { min: 0, max: 120 },
  /** Annual growth/return/inflation rates. */
  rate: { min: -0.5, max: 1 },
  /** Weights, fees, ratios, tax rates. */
  fraction: { min: 0, max: 1 },
  isaCycleYears: { min: TAX.isaMinHoldingMonths.value / 12, max: 10 },
  isaElapsedMonths: { min: 0, max: 120 * 12 },
  pensionYearOffset: { min: 0, max: 120 },
  startYear: { min: 1900, max: 2200 },
  startMonth: { min: 1, max: 12 },
} as const;

export type Range = { min: number; max: number };

export const inRange = (v: number, r: Range): boolean => Number.isFinite(v) && v >= r.min && v <= r.max;
export const isAmount = (v: number): boolean => Number.isFinite(v) && v >= 0;
