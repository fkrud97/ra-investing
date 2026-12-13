import type { Warning } from '../../engine';
import { seriesColor } from '../chartTheme';

interface Props {
  riskyWeight: number;
  equityExposure: number;
  /** 규제 위험자산 한도(dc_irp만). 없으면 기준선 없음. */
  riskCap?: number;
  reclassified: Warning[];
}

const pct = (v: number) => `${(v * 100).toFixed(1)}%`;
const clamp = (v: number) => Math.max(0, Math.min(1, v));

function Bar({ label, value, color, cap }: { label: string; value: number; color: string; cap?: number }) {
  const over = cap !== undefined && value > cap + 1e-9;
  return (
    <div className="flex flex-col gap-1">
      <div className="flex items-baseline justify-between text-xs">
        <span className="text-[var(--text-secondary)]">{label}</span>
        <span className="tabular-nums font-medium">
          {pct(value)}
          {over && <span className="ml-1 text-[var(--critical-text)]">(한도 초과)</span>}
        </span>
      </div>
      <div
        role="meter"
        aria-label={label}
        aria-valuemin={0}
        aria-valuemax={100}
        aria-valuenow={Math.round(value * 1000) / 10}
        className="relative h-3 rounded-sm bg-[var(--grid)]"
      >
        <div className="h-full rounded-sm" style={{ width: `${clamp(value) * 100}%`, background: color }} />
        {cap !== undefined && (
          <div
            aria-hidden="true"
            className="absolute -top-1 -bottom-1 w-0 border-l-2 border-dashed border-[var(--status-critical)]"
            style={{ left: `${clamp(cap) * 100}%` }}
          />
        )}
      </div>
    </div>
  );
}

/** 연금저축·DC/IRP 위험비중 막대. 의미는 텍스트로도 전달(색 단독 아님). */
export function RiskBar({ riskyWeight, equityExposure, riskCap, reclassified }: Props) {
  return (
    <div className="flex flex-col gap-2 rounded-md border border-[var(--border)] p-3">
      <Bar label="규제 위험자산 비중" value={riskyWeight} color={seriesColor(1)} cap={riskCap} />
      <Bar label="실질 주식 노출" value={equityExposure} color={seriesColor(2)} />
      {riskCap !== undefined && (
        <p className="text-xs text-[var(--text-secondary)]">
          점선: 위험자산 한도 {(riskCap * 100).toFixed(0)}%
        </p>
      )}
      {reclassified.length > 0 && (
        <ul className="flex flex-col gap-1 text-xs">
          {reclassified.map((w, i) => (
            <li key={i} className="rounded bg-[var(--warning-wash)] px-2 py-1">
              <span className="sr-only">경고: </span>
              {w.message}
            </li>
          ))}
        </ul>
      )}
    </div>
  );
}
