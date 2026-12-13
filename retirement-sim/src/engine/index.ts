export { buildEtfMap, simulate, solveMaxWithdrawal, validateScenario } from './simulate';
export { compareScenarios, toAllTaxable } from './compare';
export {
  allocationMetrics, canHold, DEFAULT_SAFE_ETF_ID, effectiveClass, suggestSafeAlternative, validateAllocation,
} from './accountRules';
export { distributionCalendar } from './dividendCalendar';
export type { CalendarCell } from './dividendCalendar';
export { parseScenario } from './schema';
export type { ParseResult } from './schema';
export type * from './types';
export { INPUT_BOUNDS } from './bounds';
