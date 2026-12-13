import { useState } from 'react';
import type { AccountKind } from '../../engine';
import { KIND_LABELS, KIND_ORDER, makeAccount } from '../../lib/accountDefaults';
import { useSimStore, useSimulation } from '../../state/store';
import { AccountCard } from '../components/AccountCard';

export function AccountsTab() {
  const scenario = useSimStore((s) => s.scenario);
  const { etfs, regulation } = useSimulation();
  const [kind, setKind] = useState<AccountKind>('taxable_kr');

  const add = () => {
    const s = useSimStore.getState();
    s.upsertAccount(makeAccount(kind, s.scenario.accounts));
  };

  const remove = (id: string) => {
    const s = useSimStore.getState();
    const sc = s.scenario;
    const acc = sc.accounts.find((a) => a.id === id);
    if (!acc) return;
    const refundRef = sc.options.refundTargetAccountId === id;
    const isaRefs = sc.accounts.filter((a) => a.isaMaturityTargetId === id);
    const message =
      refundRef || isaRefs.length > 0
        ? `“${acc.label}” 계좌는 ${[
            refundRef ? '세액공제 환급 재투자 대상' : null,
            isaRefs.length > 0 ? `ISA 만기 이전 대상(${isaRefs.map((a) => a.label).join(', ')})` : null,
          ].filter(Boolean).join(', ')}으로 지정되어 있습니다. 삭제하면 해당 지정이 해제됩니다. 삭제할까요?`
        : `“${acc.label}” 계좌를 삭제할까요?`;
    if (!window.confirm(message)) return;
    if (refundRef) s.setOptions({ refundTargetAccountId: undefined });
    for (const a of isaRefs) s.upsertAccount({ ...a, isaMaturityTargetId: undefined });
    s.removeAccount(id);
  };

  return (
    <div className="flex flex-col gap-4">
      <section className="flex flex-wrap items-end gap-3 rounded-lg border border-[var(--border)] bg-[var(--surface)] p-4">
        <div className="flex flex-col gap-1">
          <label htmlFor="new-account-kind" className="text-xs text-[var(--text-secondary)]">
            계좌 종류
          </label>
          <select
            id="new-account-kind"
            className="rounded-md border border-[var(--border)] bg-[var(--surface)] px-2 py-1.5 text-sm"
            value={kind}
            onChange={(e) => setKind(e.target.value as AccountKind)}
          >
            {KIND_ORDER.map((k) => (
              <option key={k} value={k}>
                {KIND_LABELS[k]}
              </option>
            ))}
          </select>
        </div>
        <button
          type="button"
          className="cursor-pointer rounded-md border border-[var(--accent)] bg-[var(--surface)] px-3 py-1.5 text-sm font-semibold hover:bg-[var(--page)]"
          onClick={add}
        >
          계좌 추가
        </button>
        <p className="text-xs text-[var(--text-secondary)]">
          수정 내용은 각 카드의 “저장”을 눌러야 시뮬레이션에 반영됩니다. 현재 규제: {regulation.label}
        </p>
      </section>

      {scenario.accounts.length === 0 && (
        <p className="text-sm text-[var(--text-secondary)]">계좌가 없습니다. 위에서 계좌를 추가하세요.</p>
      )}
      <div className="grid grid-cols-1 gap-4 xl:grid-cols-2">
        {scenario.accounts.map((a) => (
          <AccountCard
            key={`${a.id}:${JSON.stringify(a)}`}
            account={a}
            scenario={scenario}
            etfs={etfs}
            regulation={regulation}
            onSave={(next) => useSimStore.getState().upsertAccount(next)}
            onRemove={remove}
          />
        ))}
      </div>
    </div>
  );
}
