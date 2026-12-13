import type { Account, AccountKind, Etf, HoldingTarget, PensionClass, RegulationConfig, Warning } from './types';

const EPS = 1e-9;
export const DEFAULT_SAFE_ETF_ID = 'kodex-cd-rate-active';

export function canHold(etf: Etf, kind: AccountKind): { ok: boolean; reason?: string } {
  let reason: string | undefined;
  if (kind === 'dc_irp') {
    if (etf.listing === 'US') reason = '해외 직접투자 ETF는 DC/IRP에 편입할 수 없습니다.';
    else if (etf.isLeveraged) reason = '레버리지 ETF는 DC/IRP에 편입할 수 없습니다.';
    else if (etf.derivativeRiskOver40) reason = '파생상품 위험평가액 40% 초과 ETF는 DC/IRP에 편입할 수 없습니다.';
    else if (etf.pensionClass === 'excluded') reason = '퇴직연금 편입 불가 ETF입니다.';
  } else if (kind === 'pension_savings') {
    if (etf.listing === 'US') reason = '해외 직접투자 ETF는 연금저축에 편입할 수 없습니다.';
    else if (etf.isLeveraged) reason = '레버리지 ETF는 연금저축에 편입할 수 없습니다.';
  } else if (kind === 'isa') {
    if (etf.listing === 'US') reason = '해외 직접투자 ETF는 ISA에 편입할 수 없습니다.';
  } else if (kind === 'taxable_kr') {
    if (etf.listing !== 'KR') reason = '국내 일반계좌에는 국내 상장 ETF만 편입할 수 있습니다.';
  } else if (kind === 'taxable_us') {
    if (etf.listing !== 'US') reason = '해외 직투 계좌에는 해외 상장 ETF만 편입할 수 있습니다.';
  }
  if (!reason && !etf.allowedAccounts.includes(kind)) reason = '이 ETF의 허용 계좌 목록에 포함되지 않습니다.';
  return reason ? { ok: false, reason } : { ok: true };
}

export function effectiveClass(etf: Etf, reg: RegulationConfig): PensionClass {
  if (etf.isTDF || etf.category === 'TDF') return reg.tdfAsSafe ? 'safe' : 'risky';
  if (etf.category === '채권' || etf.category === '금리형') return 'safe';
  if (etf.category === '채권혼합') return etf.equityRatio <= reg.safeMixEquityCap + EPS ? 'safe' : 'risky';
  return etf.pensionClass;
}

export function allocationMetrics(
  holdings: HoldingTarget[], etfs: Map<string, Etf>, reg: RegulationConfig,
): { riskyWeight: number; safeWeight: number; equityExposure: number; weightSum: number } {
  let riskyWeight = 0, safeWeight = 0, equityExposure = 0, weightSum = 0;
  for (const h of holdings) {
    weightSum += h.weight;
    const etf = etfs.get(h.etfId);
    if (!etf) continue;
    if (effectiveClass(etf, reg) === 'safe') safeWeight += h.weight; else riskyWeight += h.weight;
    equityExposure += h.weight * etf.equityRatio;
  }
  return { riskyWeight, safeWeight, equityExposure, weightSum };
}

export function suggestSafeAlternative(
  holdings: HoldingTarget[], etfs: Map<string, Etf>, reg: RegulationConfig,
  defaultSafeId = DEFAULT_SAFE_ETF_ID,
): HoldingTarget[] {
  const { riskyWeight, safeWeight } = allocationMetrics(holdings, etfs, reg);
  if (riskyWeight <= reg.riskCap + EPS) return holdings.map((h) => ({ ...h }));
  const scale = reg.riskCap / riskyWeight;
  const shifted = riskyWeight - reg.riskCap;
  const isSafe = (h: HoldingTarget) => {
    const e = etfs.get(h.etfId);
    return !!e && effectiveClass(e, reg) === 'safe';
  };
  const isRisky = (h: HoldingTarget) => {
    const e = etfs.get(h.etfId);
    return !!e && effectiveClass(e, reg) !== 'safe';
  };
  const out = holdings.map((h) => {
    if (isRisky(h)) return { ...h, weight: h.weight * scale };
    if (isSafe(h) && safeWeight > 0) return { ...h, weight: h.weight + shifted * (h.weight / safeWeight) };
    return { ...h };
  });
  if (safeWeight > 0) return out;
  const existing = out.find((h) => h.etfId === defaultSafeId);
  if (existing) existing.weight += shifted;
  else out.push({ etfId: defaultSafeId, weight: shifted });
  return out;
}

export function validateAllocation(
  account: Account, etfs: Map<string, Etf>, reg: RegulationConfig,
): { ok: boolean; issues: Warning[]; suggestion?: HoldingTarget[] } {
  const issues: Warning[] = [];
  const base = { accountId: account.id };
  const { holdings } = account;

  for (const h of holdings) {
    const etf = etfs.get(h.etfId);
    if (!etf) continue;
    const r = canHold(etf, account.kind);
    if (!r.ok) issues.push({ ...base, code: 'NOT_ALLOWED', message: `${etf.name}: ${r.reason}` });
  }

  let suggestion: HoldingTarget[] | undefined;
  if (account.kind === 'dc_irp') {
    const { riskyWeight } = allocationMetrics(holdings, etfs, reg);
    if (riskyWeight > reg.riskCap + EPS) {
      issues.push({
        ...base, code: 'RISK_CAP_EXCEEDED',
        message: `위험자산 비중 ${(riskyWeight * 100).toFixed(1)}%가 한도 ${(reg.riskCap * 100).toFixed(0)}%를 초과합니다.`,
      });
      suggestion = suggestSafeAlternative(holdings, etfs, reg);
    }
    for (const h of holdings) {
      const etf = etfs.get(h.etfId);
      if (etf && (etf.category === '채권혼합' || etf.isTDF) && effectiveClass(etf, reg) !== etf.pensionClass) {
        issues.push({
          ...base, code: 'MIX_RECLASSIFIED',
          message: `${etf.name}: 현재 규제 설정에서 ${effectiveClass(etf, reg) === 'safe' ? '안전' : '위험'}자산으로 분류됩니다.`,
        });
      }
    }
  }

  if (holdings.length === 0) {
    if (account.initialBalance > 0 || account.monthlyContribution > 0) {
      issues.push({ ...base, code: 'EMPTY_HOLDINGS', message: '보유 ETF가 없어 적립금이 현금으로 남습니다.' });
    }
  } else {
    const sum = holdings.reduce((s, h) => s + h.weight, 0);
    if (Math.abs(sum - 1) > 1e-6) {
      issues.push({ ...base, code: 'WEIGHT_SUM', message: `비중 합계가 ${(sum * 100).toFixed(1)}%입니다 (100%여야 함).` });
    }
  }

  const ok = issues.every((i) => i.code === 'MIX_RECLASSIFIED');
  return suggestion ? { ok, issues, suggestion } : { ok, issues };
}
