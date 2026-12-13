import { canHold } from './accountRules';
import { distributionGross } from './holding';
import { distributionTax } from './tax';
import type { AccountKind, Etf } from './types';

export interface CalendarCell { month: number; gross: number; netByKind: Partial<Record<AccountKind, number>> }

/** 12개 셀(1~12월). 가격 변동 없음 가정: 분배금 = 금액 × 분배율 ÷ 지급 횟수.
 *  net = gross − distributionTax. canHold 실패 계정 종류는 제외한다. */
export function distributionCalendar(etf: Etf, amount: number, kinds: AccountKind[]): CalendarCell[] {
  const holdable = kinds.filter((k) => canHold(etf, k).ok);
  const holding = { etfId: etf.id, value: amount, costBasis: amount, deferredTaxable: 0 };
  return Array.from({ length: 12 }, (_, i) => {
    const month = i + 1;
    const gross = distributionGross(holding, etf, month);
    const netByKind: Partial<Record<AccountKind, number>> = {};
    for (const k of holdable) netByKind[k] = gross - distributionTax(gross, etf, k);
    return { month, gross, netByKind };
  });
}
