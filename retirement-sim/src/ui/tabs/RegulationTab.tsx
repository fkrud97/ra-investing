import { useMemo, useState } from 'react';
import { REGULATION_PRESETS } from '../../config/regulation';
import { ETF_PRESETS } from '../../data/presets';
import { simulate, type RegulationConfig } from '../../engine';
import { formatKrw } from '../../lib/format';
import { useSimStore } from '../../state/store';
import { NumberField } from '../components/NumberField';

const MAX_COMPARE = 3;

function Badge({ children, tone = 'warn' }: { children: string; tone?: 'warn' | 'info' }) {
  return (
    <span
      className={`ml-1 rounded px-1.5 py-0.5 text-xs font-medium ${
        tone === 'warn' ? 'bg-[var(--warning-wash)] text-[var(--text-primary)]' : 'bg-[var(--grid)] text-[var(--text-secondary)]'
      }`}
    >
      {children}
    </span>
  );
}

function RegulationInfo({ r }: { r: RegulationConfig }) {
  return (
    <p className="text-xs text-[var(--text-secondary)]">
      위험자산 한도 {Math.round(r.riskCap * 100)}% · 채권혼합 주식 {Math.round(r.safeMixEquityCap * 100)}% 이하 안전자산 ·
      TDF {r.tdfAsSafe ? '안전자산' : '위험자산'} · 초과 시 {r.overLimitPolicy === 'blockNewBuys' ? '신규 매수 차단' : '강제 리밸런싱'}
      <br />
      {r.note} (기준일 {r.asOf})
    </p>
  );
}

export function RegulationTab() {
  const scenario = useSimStore((s) => s.scenario);
  const setRegulationId = useSimStore((s) => s.setRegulationId);
  const upsertCustomRegulation = useSimStore((s) => s.upsertCustomRegulation);
  const [selected, setSelected] = useState<string[]>([]);
  const [draft, setDraft] = useState<RegulationConfig | null>(null);
  const [error, setError] = useState<string | null>(null);

  const all = useMemo(() => [...REGULATION_PRESETS, ...scenario.customRegulations], [scenario.customRegulations]);

  const rows = useMemo(
    () =>
      selected.flatMap((id) => {
        const reg = all.find((r) => r.id === id);
        if (!reg) return [];
        const res = simulate({ ...scenario, regulationId: id }, ETF_PRESETS);
        const failed = res.errors.length > 0;
        return [{
          reg, failed,
          afterTaxReal: res.atRetirement.afterTaxReal,
          totalTax: res.lifetime.totalTax,
          depletionAge: res.depletionAge,
          riskWarnings: res.warnings.filter((w) => w.code === 'RISK_CAP_EXCEEDED').length,
        }];
      }),
    [selected, all, scenario],
  );

  const toggle = (id: string) =>
    setSelected((prev) => (prev.includes(id) ? prev.filter((x) => x !== id) : prev.length >= MAX_COMPARE ? prev : [...prev, id]));

  const startNew = () => {
    const cur = all.find((r) => r.id === scenario.regulationId) ?? REGULATION_PRESETS[0];
    let n = 1;
    while (scenario.customRegulations.some((r) => r.id === `custom-reg-${n}`)) n += 1;
    setError(null);
    setDraft({
      ...cur, id: `custom-reg-${n}`, label: `사용자 정의 규제 ${n}`, confirmed: false,
      asOf: new Date().toISOString().slice(0, 10), note: '사용자 정의 가정',
    });
  };

  const save = () => {
    if (!draft) return;
    if (!draft.label.trim()) return setError('이름을 입력하세요.');
    if (!(draft.riskCap >= 0.5 && draft.riskCap <= 1)) return setError('위험자산 한도는 50%~100% 사이여야 합니다.');
    upsertCustomRegulation({ ...draft, label: draft.label.trim(), confirmed: false });
    setDraft(null);
    setError(null);
  };

  const patch = (p: Partial<RegulationConfig>) => setDraft((d) => (d ? { ...d, ...p } : d));
  const inputCls = 'rounded-md border border-[var(--border)] bg-[var(--surface)] px-2 py-1 text-sm';

  return (
    <div className="flex flex-col gap-4">
      <section className="rounded-lg border border-[var(--border)] bg-[var(--surface)] p-4">
        <h2 className="mb-3 text-lg font-semibold">규제 시나리오</h2>
        <div className="mb-3 flex items-center gap-2">
          <label htmlFor="reg-active" className="text-sm">현재 적용</label>
          <select
            id="reg-active"
            className={inputCls}
            value={scenario.regulationId}
            onChange={(e) => setRegulationId(e.target.value)}
          >
            {all.map((r) => (
              <option key={r.id} value={r.id}>{r.label}{r.confirmed ? '' : ' (미확정)'}</option>
            ))}
          </select>
        </div>
        <ul className="flex flex-col divide-y divide-[var(--border)]">
          {all.map((r) => {
            const isCustom = scenario.customRegulations.some((c) => c.id === r.id);
            const checked = selected.includes(r.id);
            return (
              <li key={r.id} className="flex flex-col gap-1 py-2">
                <div className="flex flex-wrap items-center gap-2">
                  <input
                    id={`cmp-${r.id}`}
                    type="checkbox"
                    aria-label={`비교: ${r.label}`}
                    checked={checked}
                    disabled={!checked && selected.length >= MAX_COMPARE}
                    onChange={() => toggle(r.id)}
                  />
                  <span className="font-medium">{r.label}</span>
                  {!r.confirmed && <Badge>미확정</Badge>}
                  {scenario.regulationId === r.id && <Badge tone="info">적용 중</Badge>}
                  {isCustom && <Badge tone="info">사용자 정의</Badge>}
                  {isCustom && (
                    <button
                      type="button"
                      className="ml-auto text-sm text-[var(--accent)]"
                      aria-label={`${r.label} 편집`}
                      onClick={() => { setError(null); setDraft(r); }}
                    >
                      편집
                    </button>
                  )}
                </div>
                <RegulationInfo r={r} />
              </li>
            );
          })}
        </ul>
        <button
          type="button"
          className="mt-3 rounded-md border border-[var(--border)] px-3 py-1.5 text-sm"
          onClick={startNew}
        >
          사용자 정의 규제 추가
        </button>
      </section>

      {draft && (
        <section className="rounded-lg border border-[var(--border)] bg-[var(--surface)] p-4" aria-label="규제 편집">
          <h3 className="mb-3 text-base font-semibold">규제 편집</h3>
          <div className="grid grid-cols-1 gap-3 sm:grid-cols-2 lg:grid-cols-3">
            <div className="flex flex-col gap-1">
              <label htmlFor="reg-label" className="text-xs text-[var(--text-secondary)]">이름</label>
              <input id="reg-label" className={inputCls} value={draft.label} onChange={(e) => patch({ label: e.target.value })} />
            </div>
            <NumberField
              label="위험자산 한도" kind="percent" value={draft.riskCap} min={50} max={100} step={5}
              hint="50%~100%" onChange={(v) => patch({ riskCap: v })}
            />
            <div className="flex flex-col gap-1">
              <label htmlFor="reg-mix" className="text-xs text-[var(--text-secondary)]">채권혼합 주식비중 상한</label>
              <select
                id="reg-mix" className={inputCls} value={String(draft.safeMixEquityCap)}
                onChange={(e) => patch({ safeMixEquityCap: Number(e.target.value) })}
              >
                <option value="0.4">40% 이하</option>
                <option value="0.5">50% 이하</option>
              </select>
            </div>
            <div className="flex flex-col gap-1">
              <label htmlFor="reg-policy" className="text-xs text-[var(--text-secondary)]">한도 초과 시 처리</label>
              <select
                id="reg-policy" className={inputCls} value={draft.overLimitPolicy}
                onChange={(e) => patch({ overLimitPolicy: e.target.value as RegulationConfig['overLimitPolicy'] })}
              >
                <option value="blockNewBuys">신규 매수 차단</option>
                <option value="forceRebalance">강제 리밸런싱</option>
              </select>
            </div>
            <label className="flex items-center gap-2 self-end text-sm">
              <input type="checkbox" checked={draft.tdfAsSafe} onChange={(e) => patch({ tdfAsSafe: e.target.checked })} />
              적격 TDF를 안전자산으로 간주
            </label>
            <div className="flex flex-col gap-1">
              <label htmlFor="reg-note" className="text-xs text-[var(--text-secondary)]">메모</label>
              <input id="reg-note" className={inputCls} value={draft.note} onChange={(e) => patch({ note: e.target.value })} />
            </div>
          </div>
          {error && <p role="alert" className="mt-2 text-sm text-[var(--critical-text)]">{error}</p>}
          <div className="mt-3 flex gap-2">
            <button type="button" className="rounded-md bg-[var(--accent)] px-3 py-1.5 text-sm font-medium text-white" onClick={save}>규제 저장</button>
            <button type="button" className="rounded-md border border-[var(--border)] px-3 py-1.5 text-sm" onClick={() => { setDraft(null); setError(null); }}>취소</button>
          </div>
        </section>
      )}

      <section className="rounded-lg border border-[var(--border)] bg-[var(--surface)] p-4">
        <h3 className="mb-2 text-base font-semibold">규제별 결과 비교</h3>
        {rows.length === 0 ? (
          <p className="text-sm text-[var(--text-secondary)]">위 목록에서 최대 {MAX_COMPARE}개를 선택하면 같은 시나리오를 각 규제로 계산해 비교합니다.</p>
        ) : (
          <div className="overflow-x-auto">
            <table aria-label="규제 비교" className="w-full min-w-[40rem] border-collapse text-right text-sm tabular-nums">
              <thead>
                <tr className="text-xs text-[var(--text-secondary)]">
                  <th scope="col" className="px-2 py-2 text-left">규제</th>
                  <th scope="col" className="px-2 py-2">은퇴 시 세후 실질자산</th>
                  <th scope="col" className="px-2 py-2">평생 세금</th>
                  <th scope="col" className="px-2 py-2">고갈 나이</th>
                  <th scope="col" className="px-2 py-2">DC 위험자산 비중 초과 경고</th>
                </tr>
              </thead>
              <tbody>
                {rows.map((r) => (
                  <tr key={r.reg.id} className="border-t border-[var(--border)]">
                    <th scope="row" className="px-2 py-1.5 text-left font-normal">
                      {r.reg.label}{!r.reg.confirmed && <Badge>미확정</Badge>}
                    </th>
                    {r.failed ? (
                      <td colSpan={4} className="px-2 py-1.5 text-left text-[var(--critical-text)]">입력 오류로 계산할 수 없습니다.</td>
                    ) : (
                      <>
                        <td className="px-2 py-1.5">{formatKrw(r.afterTaxReal)}</td>
                        <td className="px-2 py-1.5">{formatKrw(r.totalTax)}</td>
                        <td className="px-2 py-1.5">{r.depletionAge === null ? '고갈 없음' : `${Math.round(r.depletionAge * 10) / 10}세`}</td>
                        <td className="px-2 py-1.5">{r.riskWarnings}건</td>
                      </>
                    )}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </section>
    </div>
  );
}
