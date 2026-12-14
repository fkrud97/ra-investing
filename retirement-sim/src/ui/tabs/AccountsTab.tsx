import { useState } from 'react';
import type { AccountKind } from '../../engine';
import { KIND_LABELS, KIND_ORDER, makeAccount } from '../../lib/accountDefaults';
import { useEtfContext, useSimStore } from '../../state/store';
import { AccountCard } from '../components/AccountCard';
import { CompositionSection } from '../components/CompositionSection';
import { PageHeader } from '../components/PageHeader';

export function AccountsTab() {
  const scenario = useSimStore((s) => s.scenario);
  const { etfs, regulation } = useEtfContext();
  const [kind, setKind] = useState<AccountKind>('taxable_kr');

  const add = () => {
    const s = useSimStore.getState();
    s.upsertAccount(makeAccount(kind, s.scenario.accounts, etfs));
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
          ].filter(Boolean).join(', ')}으로 지정되어 있습니다. 삭제하면 해당 지정이 해제됩니다(같은 종류의 다른 계좌가 있으면 그 계좌로 변경). 삭제할까요?`
        : `“${acc.label}” 계좌를 삭제할까요?`;
    if (!window.confirm(message)) return;
    // removeAccount also clears/redirects every reference to the account.
    s.removeAccount(id);
  };

  return (
    <div className="flex flex-col gap-6">
      <PageHeader
        title="계좌·포트폴리오"
        description="계좌마다 잔액, 적립액, 보유 ETF 비중을 정합니다. 각 계좌의 ‘저장’을 눌러야 시뮬레이션에 반영됩니다."
        aside={<>현재 규제: <span className="font-medium text-[var(--text-primary)]">{regulation.label}</span></>}
      />
      <CompositionSection accounts={scenario.accounts} etfs={etfs} />
      <section className="panel flex flex-wrap items-end gap-3 p-4" aria-label="계좌 추가">
        <div className="flex w-full flex-col gap-1 sm:w-64">
          <label htmlFor="new-account-kind" className="field-label">
            계좌 종류
          </label>
          <select
            id="new-account-kind"
            className="field-input"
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
        <button type="button" className="btn btn-primary" onClick={add}>
          계좌 추가
        </button>
      </section>

      {scenario.accounts.length === 0 && (
        <p className="text-[0.875rem] text-[var(--text-secondary)]">계좌가 없습니다. 위에서 계좌를 추가하세요.</p>
      )}
      <div className="grid grid-cols-1 gap-6 xl:grid-cols-2">
        {scenario.accounts.map((a) => (
          <AccountCard
            key={a.id}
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
