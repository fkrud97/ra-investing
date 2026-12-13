import { useId, useState, type ReactNode } from 'react';
import {
  INPUT_BOUNDS,
  allocationMetrics, suggestSafeAlternative, validateAllocation,
  type Account, type Etf, type RegulationConfig, type Scenario,
} from '../../engine';
import { BLOCKING_CODES, KIND_LABELS } from '../../lib/accountDefaults';
import { HoldingsEditor } from './HoldingsEditor';
import { NumberField } from './NumberField';
import { RiskBar } from './RiskBar';

interface Props {
  account: Account;
  scenario: Scenario;
  etfs: Map<string, Etf>;
  regulation: RegulationConfig;
  onSave(a: Account): void;
  onRemove(id: string): void;
}

const inputClass =
  'w-full min-w-0 rounded-md border border-[var(--border)] bg-[var(--surface)] px-2 py-1 text-sm focus:outline-2 focus:outline-[var(--accent)]';
const btn =
  'cursor-pointer rounded-md border border-[var(--border)] bg-[var(--surface)] px-3 py-1.5 text-sm hover:bg-[var(--page)] disabled:cursor-not-allowed disabled:opacity-50';

function Field({ label, children }: { label: string; children: (id: string) => ReactNode }) {
  const id = useId();
  return (
    <div className="flex flex-col gap-1">
      <label htmlFor={id} className="text-xs text-[var(--text-secondary)]">
        {label}
      </label>
      {children(id)}
    </div>
  );
}

const won = (label: string, value: number | undefined, set: (v: number) => void, hint?: string) => (
  <NumberField label={label} suffix="원" value={value ?? 0} min={0} onChange={set} hint={hint} />
);

export function AccountCard({ account, scenario, etfs, regulation, onSave, onRemove }: Props) {
  const [draft, setDraft] = useState<Account>(account);
  const [rejected, setRejected] = useState(false);
  const [savedAt, setSavedAt] = useState(false);
  // 저장소의 계좌가 바뀌면(저장·가져오기·참조 정리) 초안을 맞춘다. 마운트는 유지.
  const [prevAccount, setPrevAccount] = useState(account);
  if (prevAccount !== account) {
    setPrevAccount(account);
    if (JSON.stringify(draft) === JSON.stringify(prevAccount)) setDraft(account);
  }
  const targetKind = (draft.isaMaturityAction ?? 'toTaxable') === 'toPension' ? 'pension_savings' : 'taxable_kr';
  const targetOk = (id: string) => scenario.accounts.some((a) => a.id === id && a.id !== draft.id && a.kind === targetKind);
  if (draft.kind === 'isa' && draft.isaMaturityTargetId && !targetOk(draft.isaMaturityTargetId)) {
    setDraft({ ...draft, isaMaturityTargetId: undefined });
  }
  const set = (patch: Partial<Account>) => {
    setDraft((d) => ({ ...d, ...patch }));
    setRejected(false);
    setSavedAt(false);
  };

  const validation = validateAllocation(draft, etfs, regulation);
  const blocking = validation.issues.filter((i) => BLOCKING_CODES.includes(i.code));
  const others = validation.issues.filter((i) => !BLOCKING_CODES.includes(i.code) && i.code !== 'MIX_RECLASSIFIED');
  const reclassified = validation.issues.filter((i) => i.code === 'MIX_RECLASSIFIED');
  const metrics = allocationMetrics(draft.holdings, etfs, regulation);
  const capExceeded = blocking.some((i) => i.code === 'RISK_CAP_EXCEEDED');
  const dirty = JSON.stringify(draft) !== JSON.stringify(account);
  const isPension = draft.kind === 'pension_savings' || draft.kind === 'dc_irp';
  const taxableLike = draft.kind === 'taxable_kr' || draft.kind === 'taxable_us' || draft.kind === 'isa';
  const otherAccounts = scenario.accounts.filter((a) => a.id !== draft.id);

  const save = () => {
    if (blocking.length > 0) {
      setRejected(true);
      return;
    }
    onSave(draft);
    setRejected(false);
    setSavedAt(true);
  };

  const applySuggestion = () => {
    const suggestion = validation.suggestion ?? suggestSafeAlternative(draft.holdings, etfs, regulation);
    set({ holdings: suggestion });
  };

  const headingId = useId();
  return (
    <section
      role="region"
      aria-label={account.label}
      className="flex flex-col gap-4 rounded-lg border border-[var(--border)] bg-[var(--surface)] p-4"
    >
      <header className="flex flex-wrap items-center justify-between gap-2">
        <div>
          <h3 id={headingId} className="text-base font-semibold">
            {draft.label}
          </h3>
          <p className="text-xs text-[var(--text-secondary)]">{KIND_LABELS[draft.kind]}</p>
        </div>
        <button type="button" className={btn} onClick={() => onRemove(account.id)}>
          삭제
        </button>
      </header>

      <div className="grid grid-cols-1 gap-3 sm:grid-cols-2 lg:grid-cols-3">
        <Field label="계좌 이름">
          {(id) => (
            <input id={id} className={inputClass} value={draft.label} onChange={(e) => set({ label: e.target.value })} />
          )}
        </Field>
        {won('초기 잔액', draft.initialBalance, (v) => set({ initialBalance: v }))}
        {taxableLike &&
          won('초기 원가(취득가)', draft.initialCostBasis ?? draft.initialBalance, (v) => set({ initialCostBasis: v }), '기본값: 초기 잔액과 동일')}
        {won('월 적립액', draft.monthlyContribution, (v) => set({ monthlyContribution: v }))}

        {draft.kind === 'isa' && (
          <>
            <Field label="ISA 유형">
              {(id) => (
                <select
                  id={id}
                  className={inputClass}
                  value={draft.isaType ?? 'general'}
                  onChange={(e) => set({ isaType: e.target.value as 'general' | 'seomin' })}
                >
                  <option value="general">일반형</option>
                  <option value="seomin">서민형</option>
                </select>
              )}
            </Field>
            <NumberField
              label="의무가입 사이클" suffix="년" step={1}
              min={INPUT_BOUNDS.isaCycleYears.min} max={INPUT_BOUNDS.isaCycleYears.max}
              value={draft.isaCycleYears ?? 3} onChange={(v) => set({ isaCycleYears: v })}
            />
            <Field label="만기 처리">
              {(id) => (
                <select
                  id={id}
                  className={inputClass}
                  value={draft.isaMaturityAction ?? 'toTaxable'}
                  onChange={(e) => {
                    const action = e.target.value as 'toPension' | 'toTaxable';
                    const target = scenario.accounts.find((a) => a.kind === (action === 'toPension' ? 'pension_savings' : 'taxable_kr'));
                    set({ isaMaturityAction: action, isaMaturityTargetId: target?.id });
                  }}
                >
                  <option value="toPension">연금계좌로 전환</option>
                  <option value="toTaxable">일반계좌로 인출</option>
                </select>
              )}
            </Field>
            <Field label="만기 이전 대상 계좌">
              {(id) => (
                <select
                  id={id}
                  className={inputClass}
                  value={draft.isaMaturityTargetId ?? ''}
                  onChange={(e) => set({ isaMaturityTargetId: e.target.value || undefined })}
                >
                  <option value="">지정 안 함</option>
                  {otherAccounts
                    .filter((a) => a.kind === ((draft.isaMaturityAction ?? 'toTaxable') === 'toPension' ? 'pension_savings' : 'taxable_kr'))
                    .map((a) => (
                    <option key={a.id} value={a.id}>
                      {a.label}
                    </option>
                  ))}
                </select>
              )}
            </Field>
            <NumberField
              label="기존 ISA 경과 개월" suffix="개월" min={0} max={INPUT_BOUNDS.isaElapsedMonths.max} step={1}
              value={draft.isaElapsedMonths ?? 0} onChange={(v) => set({ isaElapsedMonths: v })}
            />
            {won('기존 ISA 누적 과세소득', draft.initialIsaTaxableIncome, (v) => set({ initialIsaTaxableIncome: v }))}
          </>
        )}

        {draft.kind === 'dc_irp' && (
          <>
            <Field label="DC/IRP 구분">
              {(id) => (
                <select
                  id={id}
                  className={inputClass}
                  value={draft.subtype ?? 'DC'}
                  onChange={(e) => set({ subtype: e.target.value as 'DC' | 'IRP' })}
                >
                  <option value="DC">DC형 퇴직연금</option>
                  <option value="IRP">IRP</option>
                </select>
              )}
            </Field>
            {(draft.subtype ?? 'DC') === 'DC' && (
              <NumberField
                label="회사 부담률(연봉 대비)" kind="percent" step={0.1} min={0}
                value={draft.employerContributionRate ?? 1 / 12}
                onChange={(v) => set({ employerContributionRate: v })}
                hint="기본 8.3333% (연봉의 1/12)"
              />
            )}
          </>
        )}

        {isPension && (
          <>
            {won('이연퇴직소득 버킷 1 초기값', draft.initialBucket1, (v) => set({ initialBucket1: v }))}
            {won('버킷 2 초기값', draft.initialBucket2, (v) => set({ initialBucket2: v }))}
            <NumberField
              label="연금 연차 오프셋" suffix="년" min={0} max={INPUT_BOUNDS.pensionYearOffset.max} step={1}
              value={draft.pensionYearOffset ?? 0} onChange={(v) => set({ pensionYearOffset: v })}
            />
          </>
        )}
      </div>

      <HoldingsEditor
        kind={draft.kind}
        holdings={draft.holdings}
        etfs={etfs}
        onChange={(h) => set({ holdings: h })}
      />

      {isPension && (
        <RiskBar
          riskyWeight={metrics.riskyWeight}
          equityExposure={metrics.equityExposure}
          riskCap={draft.kind === 'dc_irp' ? regulation.riskCap : undefined}
          reclassified={reclassified}
        />
      )}

      {blocking.length > 0 && (
        <div role="alert" className="rounded-md border border-[var(--status-critical)] bg-[var(--critical-wash)] p-3 text-sm">
          <p className="font-semibold text-[var(--critical-text)]">
            {capExceeded ? '위험자산 한도 초과 — 이 상태로는 저장할 수 없습니다' : '편입 불가 ETF — 이 상태로는 저장할 수 없습니다'}
          </p>
          <ul className="mt-1 list-disc pl-5">
            {blocking.map((i, k) => (
              <li key={k}>{i.message}</li>
            ))}
          </ul>
          {capExceeded && (
            <button type="button" className={`${btn} mt-2`} onClick={applySuggestion}>
              안전자산 대체안 적용
            </button>
          )}
        </div>
      )}

      {others.length > 0 && (
        <ul className="flex flex-col gap-1 text-sm">
          {others.map((i, k) => (
            <li key={k} className="rounded-md bg-[var(--warning-wash)] px-3 py-1.5">
              <span className="sr-only">경고: </span>
              {i.message}
            </li>
          ))}
        </ul>
      )}

      <div className="flex flex-wrap items-center gap-2">
        <button type="button" className={`${btn} border-[var(--accent)] font-semibold`} onClick={save}>
          저장
        </button>
        <button type="button" className={btn} disabled={!dirty} onClick={() => { setDraft(account); setRejected(false); }}>
          되돌리기
        </button>
        <span className="text-xs text-[var(--text-secondary)]" aria-live="polite">
          {rejected
            ? '저장하지 못했습니다: 위 오류를 먼저 해결하세요.'
            : savedAt && !dirty
              ? '저장됨'
              : dirty
                ? '저장되지 않은 변경 사항이 있습니다'
                : ''}
        </span>
      </div>
    </section>
  );
}
