import type { RegulationConfig } from '../engine/types';

export const DEFAULT_REGULATION_ID = 'current-2026-12';

export const REGULATION_PRESETS: RegulationConfig[] = [
  {
    id: DEFAULT_REGULATION_ID,
    label: '현행 (2026.12 기준)',
    riskCap: 0.7,
    safeMixEquityCap: 0.5,
    tdfAsSafe: true,
    overLimitPolicy: 'blockNewBuys',
    asOf: '2026-12-13',
    confirmed: true,
    note: '퇴직연금 위험자산 70% 한도, 채권혼합형 주식 50% 이하 안전자산, 적격 TDF는 한도 면제.',
  },
  {
    id: 'irp-relaxed-hypothetical',
    label: 'IRP 위험자산 한도 완화 (가정)',
    riskCap: 1.0,
    safeMixEquityCap: 0.5,
    tdfAsSafe: true,
    overLimitPolicy: 'blockNewBuys',
    asOf: '2026-12-13',
    confirmed: false,
    note: '2026.10 정부 IRP 단계적 완화 발표, 법령 미확정',
  },
];

export function getRegulation(id: string, custom: RegulationConfig[]): RegulationConfig {
  const found = [...custom, ...REGULATION_PRESETS].find((r) => r.id === id);
  return found ?? REGULATION_PRESETS[0];
}
