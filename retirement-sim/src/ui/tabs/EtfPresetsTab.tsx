import { useMemo, useState } from 'react';
import { ETF_PRESETS } from '../../data/presets';
import { effectiveClass, type Etf } from '../../engine';
import { EtfSchema } from '../../engine/schema';
import { formatPct } from '../../lib/format';
import { useEtfContext, useSimStore } from '../../state/store';
import { NumberField } from '../components/NumberField';
import { PageHeader } from '../components/PageHeader';
import { hostOf, safeHref } from '../../lib/links';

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
  return <span className={tone === 'warn' ? 'badge badge-warn' : 'badge'}>{children}</span>;
}


function EditDialog({
  initial, isNew, takenIds, onSave, onClose,
}: { initial: Etf; isNew: boolean; takenIds: Set<string>; onSave(e: Etf): void; onClose(): void }) {
  const [d, setD] = useState<Etf>(initial);
  const [error, setError] = useState<string | null>(null);
  const [sourcesText, setSourcesText] = useState(initial.sources.join('\n'));
  const set = <K extends keyof Etf>(k: K, v: Etf[K]) => setD((p) => ({ ...p, [k]: v }));
  const inputCls = 'field-input';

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
    <div className="fixed inset-0 z-30 flex items-start justify-center overflow-auto bg-black/45 p-4 sm:p-8">
      <div
        role="dialog" aria-modal="true" aria-label={isNew ? '새 ETF 추가' : `${initial.name} 편집`}
        className="panel w-full max-w-3xl p-5"
      >
        <h3 className="mb-4 text-[1.0625rem] font-semibold">{isNew ? '새 ETF 추가' : `${initial.name} 편집`}</h3>
        <div className="grid grid-cols-1 gap-3 sm:grid-cols-2 lg:grid-cols-3">
          <div className="flex flex-col gap-1">
            <label htmlFor="etf-name" className="field-label">ETF 이름</label>
            <input id="etf-name" className={inputCls} value={d.name} onChange={(e) => set('name', e.target.value)} />
          </div>
          <div className="flex flex-col gap-1">
            <label htmlFor="etf-ticker" className="field-label">티커</label>
            <input id="etf-ticker" className={inputCls} value={d.ticker} disabled={!isNew} onChange={(e) => set('ticker', e.target.value)} />
          </div>
          {isNew && (
            <>
              <div className="flex flex-col gap-1">
                <label htmlFor="etf-listing" className="field-label">상장</label>
                <select id="etf-listing" className={inputCls} value={d.listing} onChange={(e) => set('listing', e.target.value as Etf['listing'])}>
                  <option value="KR">국내</option><option value="US">해외</option>
                </select>
              </div>
              <div className="flex flex-col gap-1">
                <label htmlFor="etf-cat" className="field-label">분류</label>
                <select id="etf-cat" className={inputCls} value={d.category} onChange={(e) => set('category', e.target.value as Etf['category'])}>
                  {CATEGORIES.map((c) => <option key={c} value={c}>{c}</option>)}
                </select>
              </div>
            </>
          )}
          <div className="flex flex-col gap-1">
            <label htmlFor="etf-class" className="field-label">기본 연금 분류</label>
            <select id="etf-class" className={inputCls} value={d.pensionClass} onChange={(e) => set('pensionClass', e.target.value as Etf['pensionClass'])}>
              <option value="risky">위험자산</option><option value="safe">안전자산</option><option value="excluded">연금 제외</option>
            </select>
          </div>
          <div className="flex flex-col gap-1">
            <label htmlFor="etf-freq" className="field-label">분배주기</label>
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
          <legend className="field-label">허용 계좌</legend>
          <div className="mt-1 flex flex-wrap gap-x-5 gap-y-1">
            {KINDS.map(({ kind, label }) => (
              <label key={kind} className="touch-target flex items-center gap-2 text-[0.875rem]">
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
          <legend className="field-label">플래그</legend>
          <div className="mt-1 flex flex-wrap gap-x-5 gap-y-1">
            {FLAGS.map(({ key, label }) => (
              <label key={key} className="touch-target flex items-center gap-2 text-[0.875rem]">
                <input type="checkbox" checked={d[key]} onChange={(e) => set(key, e.target.checked)} />
                {label}
              </label>
            ))}
            <label className="touch-target flex items-center gap-2 text-[0.875rem]">
              <input type="checkbox" checked={d.verified} onChange={(e) => set('verified', e.target.checked)} />
              검증됨
            </label>
          </div>
        </fieldset>
        <div className="mt-3 flex flex-col gap-1">
          <label htmlFor="etf-sources" className="field-label">출처 URL (줄마다 하나)</label>
          <textarea id="etf-sources" rows={2} className={inputCls} value={sourcesText} onChange={(e) => setSourcesText(e.target.value)} />
        </div>
        {error && <p role="alert" className="mt-3 rounded-md bg-[var(--critical-wash)] px-3 py-2 text-[0.875rem] text-[var(--critical-text)]">{error}</p>}
        <div className="mt-5 flex justify-end gap-2">
          <button type="button" className="btn" onClick={onClose}>취소</button>
          <button type="button" className="btn btn-primary" onClick={save}>저장</button>
        </div>
      </div>
    </div>
  );
}

export function EtfPresetsTab() {
  const upsertEtf = useSimStore((s) => s.upsertEtf);
  const resetEtf = useSimStore((s) => s.resetEtf);
  const scenario = useSimStore((s) => s.scenario);
  const { etfs, regulation } = useEtfContext();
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

  const headers: { label: string; num?: boolean }[] = [
    { label: '티커' }, { label: '분류' }, { label: '연금분류' },
    { label: '주식비중', num: true }, { label: '총보수', num: true }, { label: '기대수익률', num: true },
    { label: '분배율', num: true }, { label: '분배주기' }, { label: '검증' }, { label: '기준일', num: true }, { label: '출처' },
  ];

  return (
    <div className="flex flex-col gap-6">
      <PageHeader
        title="ETF 프리셋"
        description={`시뮬레이션에 쓰는 ETF 가정(수익률, 보수, 분배)입니다. 연금분류는 현재 적용 중인 규제 “${regulation.label}” 기준입니다.`}
      />
      <section className="flex flex-wrap items-end gap-3" aria-label="ETF 찾기">
        <div className="flex w-full flex-col gap-1 sm:w-60">
          <label htmlFor="etf-search" className="field-label">검색</label>
          <input
            id="etf-search" type="search" placeholder="이름 또는 티커"
            className="field-input"
            value={query} onChange={(e) => setQuery(e.target.value)}
          />
        </div>
        <div className="flex w-full flex-col gap-1 sm:w-48">
          <label htmlFor="etf-category" className="field-label">분류</label>
          <select
            id="etf-category" className="field-input"
            value={category} onChange={(e) => setCategory(e.target.value)}
          >
            <option value="">전체</option>
            {CATEGORIES.map((c) => <option key={c} value={c}>{c}</option>)}
          </select>
        </div>
        <button
          type="button" className="btn btn-primary"
          onClick={() => setEditing({ etf: blankEtf(), isNew: true })}
        >
          새 ETF 추가
        </button>
        <span className="text-[0.8125rem] text-[var(--text-secondary)] sm:ml-auto" aria-live="polite">{rows.length}개 표시</span>
      </section>

      <div className="panel max-h-[40rem] overflow-auto">
        <table className="data-table min-w-[74rem]">
          <thead>
            <tr>
              <th scope="col" className="sticky left-0 z-[3] min-w-[9rem] sm:min-w-[15rem] border-r border-[var(--border)]">이름</th>
              <th scope="col"><span className="sr-only">작업</span></th>
              {headers.map((h) => (
                <th key={h.label} scope="col" className={h.num ? 'num' : undefined}>{h.label}</th>
              ))}
            </tr>
          </thead>
          <tbody>
            {rows.map((e) => {
              const edited = presetIds.has(e.id) && scenario.etfOverrides[e.id] !== undefined;
              const custom = !presetIds.has(e.id);
              return (
                <tr key={e.id}>
                  <th scope="row" className="sticky left-0 z-[1] min-w-[9rem] max-w-[11rem] sm:min-w-[15rem] sm:max-w-[18rem] border-r border-[var(--border)] bg-[var(--surface)]">
                    <span className="block">{e.name}</span>
                    {(edited || custom || !e.verified) && (
                      <span className="mt-1 flex flex-wrap gap-1">
                        {edited && <Badge tone="info">수정됨</Badge>}
                        {custom && <Badge tone="info">사용자 추가</Badge>}
                        {!e.verified && <Badge tone="warn">미확인</Badge>}
                      </span>
                    )}
                  </th>
                  <td className="whitespace-nowrap">
                    <span className="flex gap-3">
                      <button type="button" className="btn-text touch-target" aria-label={`${e.name} 편집`} onClick={() => setEditing({ etf: e, isNew: false })}>편집</button>
                      {(edited || custom) && (
                        <button type="button" className="btn-text touch-target text-[var(--text-secondary)]" aria-label={custom ? `${e.name} 삭제` : `${e.name} 원복`} onClick={() => resetEtf(e.id)}>
                          {custom ? '삭제' : '원복'}
                        </button>
                      )}
                    </span>
                  </td>
                  <td className="whitespace-nowrap">{e.ticker}</td>
                  <td className="whitespace-nowrap">{e.category}</td>
                  <td className="whitespace-nowrap">{CLASS_LABEL[effectiveClass(e, regulation)]}</td>
                  <td className="num">{formatPct(e.equityRatio, 0)}</td>
                  <td className="num">{formatPct(e.totalFee, 3)}</td>
                  <td className="num">{formatPct(e.expectedReturn)}</td>
                  <td className="num">{formatPct(e.expectedYield)}</td>
                  <td className="whitespace-nowrap">{FREQ[e.distributionFreq]}</td>
                  <td className={`whitespace-nowrap ${e.verified ? '' : 'text-[var(--warning-text)]'}`}>{e.verified ? '확인' : '미확인'}</td>
                  <td className="num">{e.asOf}</td>
                  <td className="min-w-[10rem]">
                    <ul className="flex flex-col gap-0.5">
                      {e.sources.map((u) => (
                        <li key={u} className="break-all">
                          {safeHref(u) ? (
                            <a href={u} target="_blank" rel="noopener noreferrer" className="underline">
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
