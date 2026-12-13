import { useMemo, useState } from 'react';
import { ETF_PRESETS } from '../../data/presets';
import { effectiveClass, type Etf } from '../../engine';
import { EtfSchema } from '../../engine/schema';
import { formatPct } from '../../lib/format';
import { useSimStore, useSimulation } from '../../state/store';
import { NumberField } from '../components/NumberField';

type Kind = Etf['allowedAccounts'][number];
const KINDS: { kind: Kind; label: string }[] = [
  { kind: 'taxable_kr', label: '일반(국내)' }, { kind: 'taxable_us', label: '해외직투' },
  { kind: 'isa', label: 'ISA' }, { kind: 'pension_savings', label: '연금저축' }, { kind: 'dc_irp', label: 'DC/IRP' },
];
const FREQ: Record<Etf['distributionFreq'], string> = {
  none: '없음', monthly: '월', quarterly: '분기', semiannual: '반기', annual: '연',
};
const CLASS_LABEL = { risky: '위험', safe: '안전', excluded: '제외' } as const;
const CATEGORIES: Etf['category'][] = ['국내주식', '국내상장해외주식', '커버드콜', '채권혼합', '채권', '금리형', 'TDF', '해외직투'];
const FLAGS: { key: 'isTR' | 'isLeveraged' | 'derivativeRiskOver40' | 'isTDF'; label: string }[] = [
  { key: 'isTR', label: 'TR(분배금 없음)' }, { key: 'isLeveraged', label: '레버리지' },
  { key: 'derivativeRiskOver40', label: '파생 위험평가액 40% 초과' }, { key: 'isTDF', label: 'TDF' },
];

function blankEtf(): Etf {
  return {
    id: '', name: '', ticker: '', listing: 'KR', category: '국내주식', pensionClass: 'risky',
    equityRatio: 1, taxableGainRatio: 1, allowedAccounts: ['taxable_kr', 'isa', 'pension_savings', 'dc_irp'],
    isTR: false, distributionFreq: 'none', taxFreeRatio: 0, expectedReturn: 0.07, expectedYield: 0,
    totalFee: 0.003, isLeveraged: false, derivativeRiskOver40: false, isTDF: false,
    asOf: new Date().toISOString().slice(0, 10), verified: false, sources: [],
  };
}

function Badge({ children, tone }: { children: string; tone: 'warn' | 'info' }) {
  return (
    <span
      className={`ml-1 whitespace-nowrap rounded px-1.5 py-0.5 text-xs font-medium ${
        tone === 'warn' ? 'bg-[var(--warning-wash)] text-[var(--text-primary)]' : 'bg-[var(--grid)] text-[var(--text-secondary)]'
      }`}
    >
      {children}
    </span>
  );
}

function hostOf(url: string): string {
  try { return new URL(url).hostname.replace(/^www\./, ''); } catch { return url; }
}
const safeHref = (u: string) => (/^https?:\/\//i.test(u) ? u : undefined);

function EditDialog({
  initial, isNew, takenIds, onSave, onClose,
}: { initial: Etf; isNew: boolean; takenIds: Set<string>; onSave(e: Etf): void; onClose(): void }) {
  const [d, setD] = useState<Etf>(initial);
  const [error, setError] = useState<string | null>(null);
  const [sourcesText, setSourcesText] = useState(initial.sources.join('\n'));
  const set = <K extends keyof Etf>(k: K, v: Etf[K]) => setD((p) => ({ ...p, [k]: v }));
  const inputCls = 'w-full rounded-md border border-[var(--border)] bg-[var(--surface)] px-2 py-1 text-sm';

  const save = () => {
    let next: Etf = { ...d, sources: sourcesText.split('\n').map((s) => s.trim()).filter(Boolean) };
    if (isNew) {
      const base = `custom-${next.ticker.trim().toLowerCase().replace(/[^a-z0-9가-힣]+/g, '-').replace(/^-+|-+$/g, '')}`;
      if (base === 'custom-') return setError('티커를 입력하세요.');
      let id = base, n = 2;
      while (takenIds.has(id)) id = `${base}-${n++}`;
      next = { ...next, id };
    }
    if (!next.name.trim()) return setError('ETF 이름을 입력하세요.');
    const parsed = EtfSchema.safeParse(next);
    if (!parsed.success) {
      return setError(parsed.error.issues.map((i) => `${i.path.join('.')}: ${i.message}`).join(' / '));
    }
    for (const k of ['equityRatio', 'taxableGainRatio', 'taxFreeRatio', 'expectedYield'] as const) {
      if (next[k] < 0 || next[k] > 1) return setError('비율 값은 0%~100% 사이여야 합니다.');
    }
    if (next.totalFee < 0 || next.totalFee > 0.1) return setError('총보수는 0%~10% 사이여야 합니다.');
    if (next.allowedAccounts.length === 0) return setError('허용 계좌를 하나 이상 선택하세요.');
    onSave(parsed.data);
  };

  return (
    <div className="fixed inset-0 z-30 flex items-start justify-center overflow-auto bg-black/40 p-4">
      <div
        role="dialog" aria-modal="true" aria-label={isNew ? '새 ETF 추가' : `${initial.name} 편집`}
        className="w-full max-w-3xl rounded-lg border border-[var(--border)] bg-[var(--surface)] p-5 shadow-xl"
      >
        <h3 className="mb-3 text-lg font-semibold">{isNew ? '새 ETF 추가' : `${initial.name} 편집`}</h3>
        <div className="grid grid-cols-1 gap-3 sm:grid-cols-2 lg:grid-cols-3">
          <div className="flex flex-col gap-1">
            <label htmlFor="etf-name" className="text-xs text-[var(--text-secondary)]">ETF 이름</label>
            <input id="etf-name" className={inputCls} value={d.name} onChange={(e) => set('name', e.target.value)} />
          </div>
          <div className="flex flex-col gap-1">
            <label htmlFor="etf-ticker" className="text-xs text-[var(--text-secondary)]">티커</label>
            <input id="etf-ticker" className={inputCls} value={d.ticker} disabled={!isNew} onChange={(e) => set('ticker', e.target.value)} />
          </div>
          {isNew && (
            <>
              <div className="flex flex-col gap-1">
                <label htmlFor="etf-listing" className="text-xs text-[var(--text-secondary)]">상장</label>
                <select id="etf-listing" className={inputCls} value={d.listing} onChange={(e) => set('listing', e.target.value as Etf['listing'])}>
                  <option value="KR">국내</option><option value="US">해외</option>
                </select>
              </div>
              <div className="flex flex-col gap-1">
                <label htmlFor="etf-cat" className="text-xs text-[var(--text-secondary)]">분류</label>
                <select id="etf-cat" className={inputCls} value={d.category} onChange={(e) => set('category', e.target.value as Etf['category'])}>
                  {CATEGORIES.map((c) => <option key={c} value={c}>{c}</option>)}
                </select>
              </div>
            </>
          )}
          <div className="flex flex-col gap-1">
            <label htmlFor="etf-class" className="text-xs text-[var(--text-secondary)]">기본 연금 분류</label>
            <select id="etf-class" className={inputCls} value={d.pensionClass} onChange={(e) => set('pensionClass', e.target.value as Etf['pensionClass'])}>
              <option value="risky">위험자산</option><option value="safe">안전자산</option><option value="excluded">연금 제외</option>
            </select>
          </div>
          <div className="flex flex-col gap-1">
            <label htmlFor="etf-freq" className="text-xs text-[var(--text-secondary)]">분배주기</label>
            <select id="etf-freq" className={inputCls} value={d.distributionFreq} onChange={(e) => set('distributionFreq', e.target.value as Etf['distributionFreq'])}>
              {Object.entries(FREQ).map(([k, v]) => <option key={k} value={k}>{v}</option>)}
            </select>
          </div>
          <NumberField label="주식비중" kind="percent" value={d.equityRatio} onChange={(v) => set('equityRatio', v)} />
          <NumberField label="총보수" kind="percent" step={0.01} value={d.totalFee} onChange={(v) => set('totalFee', v)} />
          <NumberField label="기대수익률" kind="percent" value={d.expectedReturn} onChange={(v) => set('expectedReturn', v)} />
          <NumberField label="분배율" kind="percent" value={d.expectedYield} onChange={(v) => set('expectedYield', v)} />
          <NumberField label="과세대상 이익 비율" kind="percent" value={d.taxableGainRatio} onChange={(v) => set('taxableGainRatio', v)} />
          <NumberField label="분배금 비과세 비율" kind="percent" value={d.taxFreeRatio} onChange={(v) => set('taxFreeRatio', v)} />
        </div>
        <fieldset className="mt-3">
          <legend className="text-xs text-[var(--text-secondary)]">허용 계좌</legend>
          <div className="flex flex-wrap gap-x-4 gap-y-1">
            {KINDS.map(({ kind, label }) => (
              <label key={kind} className="flex items-center gap-1 text-sm">
                <input
                  type="checkbox" checked={d.allowedAccounts.includes(kind)}
                  onChange={(e) => set('allowedAccounts', e.target.checked ? [...d.allowedAccounts, kind] : d.allowedAccounts.filter((k) => k !== kind))}
                />
                {label}
              </label>
            ))}
          </div>
        </fieldset>
        <fieldset className="mt-3">
          <legend className="text-xs text-[var(--text-secondary)]">플래그</legend>
          <div className="flex flex-wrap gap-x-4 gap-y-1">
            {FLAGS.map(({ key, label }) => (
              <label key={key} className="flex items-center gap-1 text-sm">
                <input type="checkbox" checked={d[key]} onChange={(e) => set(key, e.target.checked)} />
                {label}
              </label>
            ))}
            <label className="flex items-center gap-1 text-sm">
              <input type="checkbox" checked={d.verified} onChange={(e) => set('verified', e.target.checked)} />
              검증됨
            </label>
          </div>
        </fieldset>
        <div className="mt-3 flex flex-col gap-1">
          <label htmlFor="etf-sources" className="text-xs text-[var(--text-secondary)]">출처 URL (줄마다 하나)</label>
          <textarea id="etf-sources" rows={2} className={inputCls} value={sourcesText} onChange={(e) => setSourcesText(e.target.value)} />
        </div>
        {error && <p role="alert" className="mt-2 text-sm text-[var(--critical-text)]">{error}</p>}
        <div className="mt-4 flex justify-end gap-2">
          <button type="button" className="rounded-md border border-[var(--border)] px-3 py-1.5 text-sm" onClick={onClose}>취소</button>
          <button type="button" className="rounded-md bg-[var(--accent)] px-3 py-1.5 text-sm font-medium text-white" onClick={save}>저장</button>
        </div>
      </div>
    </div>
  );
}

export function EtfPresetsTab() {
  const upsertEtf = useSimStore((s) => s.upsertEtf);
  const resetEtf = useSimStore((s) => s.resetEtf);
  const scenario = useSimStore((s) => s.scenario);
  const { etfs, regulation } = useSimulation();
  const [query, setQuery] = useState('');
  const [category, setCategory] = useState('');
  const [editing, setEditing] = useState<{ etf: Etf; isNew: boolean } | null>(null);

  const presetIds = useMemo(() => new Set(ETF_PRESETS.map((e) => e.id)), []);
  const rows = useMemo(() => {
    const q = query.trim().toLowerCase();
    return [...etfs.values()].filter(
      (e) => (!category || e.category === category) &&
        (!q || e.name.toLowerCase().includes(q) || e.ticker.toLowerCase().includes(q)),
    );
  }, [etfs, query, category]);

  return (
    <div className="flex flex-col gap-4">
      <section className="rounded-lg border border-[var(--border)] bg-[var(--surface)] p-4">
        <h2 className="mb-3 text-lg font-semibold">ETF 프리셋</h2>
        <div className="flex flex-wrap items-end gap-3">
          <div className="flex flex-col gap-1">
            <label htmlFor="etf-search" className="text-xs text-[var(--text-secondary)]">검색</label>
            <input
              id="etf-search" type="search" placeholder="이름 또는 티커"
              className="rounded-md border border-[var(--border)] bg-[var(--surface)] px-2 py-1 text-sm"
              value={query} onChange={(e) => setQuery(e.target.value)}
            />
          </div>
          <div className="flex flex-col gap-1">
            <label htmlFor="etf-category" className="text-xs text-[var(--text-secondary)]">분류</label>
            <select
              id="etf-category" className="rounded-md border border-[var(--border)] bg-[var(--surface)] px-2 py-1 text-sm"
              value={category} onChange={(e) => setCategory(e.target.value)}
            >
              <option value="">전체</option>
              {CATEGORIES.map((c) => <option key={c} value={c}>{c}</option>)}
            </select>
          </div>
          <button
            type="button" className="rounded-md bg-[var(--accent)] px-3 py-1.5 text-sm font-medium text-white"
            onClick={() => setEditing({ etf: blankEtf(), isNew: true })}
          >
            새 ETF 추가
          </button>
          <span className="text-sm text-[var(--text-secondary)]">{rows.length}개 · 연금분류는 현재 규제({regulation.label}) 기준</span>
        </div>
      </section>

      <section className="rounded-lg border border-[var(--border)] bg-[var(--surface)]">
        <div className="max-h-[36rem] overflow-auto">
          <table className="w-full min-w-[70rem] border-collapse [&_td]:whitespace-nowrap [&_th]:whitespace-nowrap text-right text-sm tabular-nums">
            <thead className="sticky top-0 z-10 bg-[var(--surface)] shadow-[0_1px_0_var(--border)]">
              <tr className="text-xs text-[var(--text-secondary)]">
                {['이름', '', '티커', '분류', '연금분류', '주식비중', '총보수', '기대수익률', '분배율', '분배주기', '검증', '기준일', '출처'].map((h, i) => (
                  <th key={i} scope="col" className={`px-2 py-2 ${i < 5 ? 'text-left' : ''}`}>{h}</th>
                ))}
              </tr>
            </thead>
            <tbody>
              {rows.map((e) => {
                const edited = presetIds.has(e.id) && scenario.etfOverrides[e.id] !== undefined;
                const custom = !presetIds.has(e.id);
                return (
                  <tr key={e.id} className="border-t border-[var(--border)]">
                    <th scope="row" className="px-2 py-1.5 text-left font-normal">
                      {e.name}
                      {edited && <Badge tone="info">수정됨</Badge>}
                      {custom && <Badge tone="info">사용자 추가</Badge>}
                      {!e.verified && <Badge tone="warn">미확인</Badge>}
                    </th>
                    <td className="text-left whitespace-nowrap px-2 py-1.5">
                      <button type="button" className="mr-2 text-[var(--accent)]" aria-label={`${e.name} 편집`} onClick={() => setEditing({ etf: e, isNew: false })}>편집</button>
                      {(edited || custom) && (
                        <button type="button" className="text-[var(--text-secondary)] underline" aria-label={custom ? `${e.name} 삭제` : `${e.name} 원복`} onClick={() => resetEtf(e.id)}>
                          {custom ? '삭제' : '원복'}
                        </button>
                      )}
                    </td>
                    <td className="px-2 py-1.5 text-left">{e.ticker}</td>
                    <td className="px-2 py-1.5 text-left">{e.category}</td>
                    <td className="px-2 py-1.5 text-left">{CLASS_LABEL[effectiveClass(e, regulation)]}</td>
                    <td className="px-2 py-1.5">{formatPct(e.equityRatio, 0)}</td>
                    <td className="px-2 py-1.5">{formatPct(e.totalFee, 3)}</td>
                    <td className="px-2 py-1.5">{formatPct(e.expectedReturn)}</td>
                    <td className="px-2 py-1.5">{formatPct(e.expectedYield)}</td>
                    <td className="px-2 py-1.5">{FREQ[e.distributionFreq]}</td>
                    <td className="px-2 py-1.5">{e.verified ? '확인' : '미확인'}</td>
                    <td className="px-2 py-1.5">{e.asOf}</td>
                    <td className="px-2 py-1.5 text-left">
                      <ul className="flex flex-col">
                        {e.sources.map((u) => (
                          <li key={u}>
                            {safeHref(u) ? (
                              <a href={u} target="_blank" rel="noopener noreferrer" className="text-[var(--accent)] underline">
                                {hostOf(u)}
                              </a>
                            ) : u}
                          </li>
                        ))}
                      </ul>
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      </section>

      {editing && (
        <EditDialog
          key={editing.etf.id || 'new'}
          initial={editing.etf}
          isNew={editing.isNew}
          takenIds={new Set(etfs.keys())}
          onSave={(e) => { upsertEtf(e); setEditing(null); }}
          onClose={() => setEditing(null)}
        />
      )}
    </div>
  );
}
