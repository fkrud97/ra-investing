import { useMemo, useState } from 'react';
import { REGULATION_PRESETS } from '../../config/regulation';
import { ETF_PRESETS } from '../../data/presets';
import { simulate, type RegulationConfig } from '../../engine';
import { formatKrw } from '../../lib/format';
import { useSimStore } from '../../state/store';
import { NumberField } from '../components/NumberField';
import { PageHeader, SectionTitle } from '../components/PageHeader';

const MAX_COMPARE = 3;

function Badge({ children, tone = 'warn' }: { children: string; tone?: 'warn' | 'info' | 'accent' }) {
  return <span className={tone === 'warn' ? 'badge badge-warn' : tone === 'accent' ? 'badge badge-accent' : 'badge'}>{children}</span>;
}

function RegulationInfo({ r }: { r: RegulationConfig }) {
  const facts: [string, string][] = [
    ['위험자산 한도', `${Math.round(r.riskCap * 100)}%`],
    ['채권혼합 안전자산', `주식 ${Math.round(r.safeMixEquityCap * 100)}% 이하`],
    ['TDF', r.tdfAsSafe ? '안전자산' : '위험자산'],
    ['한도 초과 시', r.overLimitPolicy === 'blockNewBuys' ? '신규 매수 차단' : '강제 리밸런싱'],
  ];
  return (
    <div className="flex flex-col gap-1.5">
      <dl className="grid grid-cols-2 gap-x-6 gap-y-1 text-[0.8125rem] sm:grid-cols-4">
        {facts.map(([k, v]) => (
          <div key={k} className="flex flex-col">
            <dt className="text-[var(--text-secondary)]">{k}</dt>
            <dd className="font-medium">{v}</dd>
          </div>
        ))}
      </dl>
      <p className="text-[0.8125rem] text-[var(--text-secondary)]">
        {r.note} (기준일 {r.asOf})
      </p>
    </div>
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
  const inputCls = 'field-input';

  return (
    <div className="flex flex-col gap-8">
      <PageHeader
        title="규제 시나리오"
        description="연금계좌 위험자산 한도 같은 규제 가정을 고르고, 같은 시나리오를 규제별로 계산해 비교합니다."
      />

      <section className="flex flex-col gap-3" aria-labelledby="reg-list-title">
        <div className="flex flex-wrap items-end justify-between gap-3">
          <SectionTitle id="reg-list-title" title="규제 목록" description={`비교할 규제를 최대 ${MAX_COMPARE}개까지 체크하세요.`} />
          <div className="flex w-full flex-col gap-1 sm:w-72">
            <label htmlFor="reg-active" className="field-label">현재 적용</label>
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
        </div>
        <ul className="panel flex flex-col divide-y divide-[var(--border)]">
          {all.map((r) => {
            const isCustom = scenario.customRegulations.some((c) => c.id === r.id);
            const checked = selected.includes(r.id);
            return (
              <li key={r.id} className="flex gap-3 px-4 py-3.5 sm:px-5">
                <span className="touch-target flex shrink-0 items-start justify-center pt-0.5">
                  <input
                    id={`cmp-${r.id}`}
                    type="checkbox"
                    aria-label={`비교: ${r.label}`}
                    checked={checked}
                    disabled={!checked && selected.length >= MAX_COMPARE}
                    onChange={() => toggle(r.id)}
                  />
                </span>
                <div className="flex min-w-0 flex-1 flex-col gap-2">
                  <div className="flex flex-wrap items-center gap-2">
                    <label htmlFor={`cmp-${r.id}`} className="cursor-pointer font-semibold">{r.label}</label>
                    {!r.confirmed && <Badge>미확정</Badge>}
                    {scenario.regulationId === r.id && <Badge tone="accent">적용 중</Badge>}
                    {isCustom && <Badge tone="info">사용자 정의</Badge>}
                    {isCustom && (
                      <button
                        type="button"
                        className="btn-text touch-target ml-auto"
                        aria-label={`${r.label} 편집`}
                        onClick={() => { setError(null); setDraft(r); }}
                      >
                        편집
                      </button>
                    )}
                  </div>
                  <RegulationInfo r={r} />
                </div>
              </li>
            );
          })}
        </ul>
        <div>
          <button type="button" className="btn" onClick={startNew}>
            사용자 정의 규제 추가
          </button>
        </div>
      </section>

      {draft && (
        <section className="panel p-4 sm:p-5" aria-label="규제 편집">
          <h3 className="mb-4 text-[1.0625rem] font-semibold">규제 편집</h3>
          <div className="grid grid-cols-1 gap-3 sm:grid-cols-2 lg:grid-cols-3">
            <div className="flex flex-col gap-1">
              <label htmlFor="reg-label" className="field-label">이름</label>
              <input id="reg-label" className={inputCls} value={draft.label} onChange={(e) => patch({ label: e.target.value })} />
            </div>
            <NumberField
              label="위험자산 한도" kind="percent" value={draft.riskCap} min={50} max={100} step={5}
              hint="50%~100%" onChange={(v) => patch({ riskCap: v })}
            />
            <div className="flex flex-col gap-1">
              <label htmlFor="reg-mix" className="field-label">채권혼합 주식비중 상한</label>
              <select
                id="reg-mix" className={inputCls} value={String(draft.safeMixEquityCap)}
                onChange={(e) => patch({ safeMixEquityCap: Number(e.target.value) })}
              >
                <option value="0.4">40% 이하</option>
                <option value="0.5">50% 이하</option>
              </select>
            </div>
            <div className="flex flex-col gap-1">
              <label htmlFor="reg-policy" className="field-label">한도 초과 시 처리</label>
              <select
                id="reg-policy" className={inputCls} value={draft.overLimitPolicy}
                onChange={(e) => patch({ overLimitPolicy: e.target.value as RegulationConfig['overLimitPolicy'] })}
              >
                <option value="blockNewBuys">신규 매수 차단</option>
                <option value="forceRebalance">강제 리밸런싱</option>
              </select>
            </div>
            <div className="flex flex-col gap-1">
              <label htmlFor="reg-note" className="field-label">메모</label>
              <input id="reg-note" className={inputCls} value={draft.note} onChange={(e) => patch({ note: e.target.value })} />
            </div>
            <label className="touch-target flex items-center gap-2 self-end py-2 text-[0.875rem]">
              <input type="checkbox" checked={draft.tdfAsSafe} onChange={(e) => patch({ tdfAsSafe: e.target.checked })} />
              적격 TDF를 안전자산으로 간주
            </label>
          </div>
          {error && <p role="alert" className="mt-3 rounded-md bg-[var(--critical-wash)] px-3 py-2 text-[0.875rem] text-[var(--critical-text)]">{error}</p>}
          <div className="mt-4 flex gap-2">
            <button type="button" className="btn btn-primary" onClick={save}>규제 저장</button>
            <button type="button" className="btn" onClick={() => { setDraft(null); setError(null); }}>취소</button>
          </div>
        </section>
      )}

      <section className="flex flex-col gap-3" aria-labelledby="reg-compare-title">
        <SectionTitle
          id="reg-compare-title"
          title="규제별 결과 비교"
          description="같은 시나리오를 선택한 규제로 각각 계산한 결과입니다."
        />
        {rows.length === 0 ? (
          <p className="panel px-4 py-6 text-[0.875rem] text-[var(--text-secondary)] sm:px-5">
            위 목록에서 최대 {MAX_COMPARE}개를 선택하면 같은 시나리오를 각 규제로 계산해 비교합니다.
          </p>
        ) : (
          <div className="panel overflow-x-auto">
            <table aria-label="규제 비교" className="data-table min-w-[40rem]">
              <thead>
                <tr>
                  <th scope="col">규제</th>
                  <th scope="col" className="num">은퇴 시 세후 실질자산</th>
                  <th scope="col" className="num">평생 세금</th>
                  <th scope="col" className="num">고갈 나이</th>
                  <th scope="col" className="num">DC 위험자산 비중 초과 경고</th>
                </tr>
              </thead>
              <tbody>
                {rows.map((r) => (
                  <tr key={r.reg.id}>
                    <th scope="row">
                      <span className="flex flex-wrap items-center gap-1.5">
                        {r.reg.label}{!r.reg.confirmed && <Badge>미확정</Badge>}
                      </span>
                    </th>
                    {r.failed ? (
                      <td colSpan={4} className="text-[var(--critical-text)]">입력 오류로 계산할 수 없습니다. 시뮬레이터 탭의 입력 오류를 먼저 고치세요.</td>
                    ) : (
                      <>
                        <td className="num">{formatKrw(r.afterTaxReal)}</td>
                        <td className="num">{formatKrw(r.totalTax)}</td>
                        <td className="num">{r.depletionAge === null ? '고갈 없음' : `${Math.round(r.depletionAge * 10) / 10}세`}</td>
                        <td className="num">{r.riskWarnings}건</td>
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
