import { canHold, type Account, type AccountKind, type Etf } from '../engine';

export const KIND_LABELS: Record<AccountKind, string> = {
  taxable_kr: '일반(국내)',
  taxable_us: '해외직투',
  isa: 'ISA(중개형)',
  pension_savings: '연금저축펀드',
  dc_irp: '퇴직연금 DC/IRP',
};

export const KIND_ORDER: AccountKind[] = ['taxable_kr', 'taxable_us', 'isa', 'pension_savings', 'dc_irp'];

/** 저장을 막는 검증 코드 (그 외 경고는 표시만 하고 저장 허용) */
export const BLOCKING_CODES = ['RISK_CAP_EXCEEDED', 'NOT_ALLOWED'];

/** `acc-<n>` 중 아직 쓰이지 않은 가장 작은 n */
export function nextAccountId(accounts: Account[]): string {
  const used = new Set(accounts.map((a) => a.id));
  let n = 1;
  while (used.has(`acc-${n}`)) n += 1;
  return `acc-${n}`;
}

/** 기본 ETF id가 맵에 없거나 편입 불가면 첫 편입 가능 ETF로 대체 */
function pick(id: string, kind: AccountKind, etfs?: Map<string, Etf>): string {
  if (!etfs) return id;
  const e = etfs.get(id);
  if (e && canHold(e, kind).ok) return id;
  for (const c of etfs.values()) if (canHold(c, kind).ok) return c.id;
  return id;
}

export function makeAccount(kind: AccountKind, accounts: Account[], etfs?: Map<string, Etf>): Account {
  const h = (id: string, w: number) => ({ etfId: pick(id, kind, etfs), weight: w });
  const base = {
    id: nextAccountId(accounts), kind, label: KIND_LABELS[kind],
    initialBalance: 0, monthlyContribution: 100_000,
  };
  switch (kind) {
    case 'taxable_kr':
      return { ...base, holdings: [h('kodex-200', 1)] };
    case 'taxable_us':
      return { ...base, holdings: [h('voo', 1)] };
    case 'isa': {
      const pension = accounts.find((a) => a.kind === 'pension_savings');
      return {
        ...base, isaType: 'general', isaCycleYears: 3,
        holdings: [h('tiger-us-sp500', 1)],
        ...(pension ? { isaMaturityAction: 'toPension' as const, isaMaturityTargetId: pension.id } : { isaMaturityAction: 'toTaxable' as const }),
      };
    }
    case 'pension_savings':
      return { ...base, holdings: [h('tiger-us-sp500', 1)] };
    case 'dc_irp':
      return {
        ...base, label: 'DC형 퇴직연금', subtype: 'DC', employerContributionRate: 1 / 12,
        holdings: [h('tiger-us-sp500', 0.7), h('kodex-cd-rate-active', 0.3)],
      };
  }
}
