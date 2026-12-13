import type { ReactNode } from 'react';
import { INPUT_BOUNDS, type Account, type Options, type Profile } from '../../engine';
import { formatKrw } from '../../lib/format';
import { NumberField } from './NumberField';

export const LIFE_ANNUITY_NOTE = '연금저축펀드/IRP는 종신형 선택 불가, 보험사 종신연금 이전 가정';
export const REFUND_TARGET_NOTE = '대상 미지정 시 첫 연금계좌로 재투자';

interface Props {
  profile: Profile;
  options: Options;
  accounts: Account[];
  setProfile(p: Partial<Profile>): void;
  setOptions(o: Partial<Options>): void;
}

function Toggle({ label, checked, onChange, children }: {
  label: string; checked: boolean; onChange(v: boolean): void; children?: ReactNode;
}) {
  return (
    <div className="flex flex-col gap-1">
      <label className="flex cursor-pointer items-center gap-2 text-sm">
        <input
          type="checkbox"
          className="h-4 w-4 accent-[var(--accent)]"
          checked={checked}
          onChange={(e) => onChange(e.target.checked)}
        />
        {label}
      </label>
      {children}
    </div>
  );
}

function Group({ title, children }: { title: string; children: ReactNode }) {
  return (
    <fieldset className="flex flex-col gap-3">
      <legend className="mb-2 text-sm font-semibold">{title}</legend>
      {children}
    </fieldset>
  );
}

export function ProfileForm({ profile: p, options: o, accounts, setProfile, setOptions }: Props) {
  return (
    <form
      className="grid gap-6 rounded-lg border border-[var(--border)] bg-[var(--surface)] p-4 md:grid-cols-3"
      aria-label="기본 정보"
      onSubmit={(e) => e.preventDefault()}
    >
      <Group title="나이">
        <div className="grid grid-cols-2 gap-3">
          <NumberField label="현재 나이" suffix="세" min={INPUT_BOUNDS.age.min} max={INPUT_BOUNDS.age.max} value={p.currentAge} onChange={(v) => setProfile({ currentAge: v })} />
          <NumberField label="은퇴 나이" suffix="세" min={INPUT_BOUNDS.age.min} max={INPUT_BOUNDS.age.max} value={p.retirementAge} onChange={(v) => setProfile({ retirementAge: v })} />
          <NumberField label="연금 개시 나이" suffix="세" min={INPUT_BOUNDS.age.min} max={INPUT_BOUNDS.age.max} value={p.pensionStartAge} onChange={(v) => setProfile({ pensionStartAge: v })} />
          <NumberField label="종료 나이" suffix="세" min={INPUT_BOUNDS.age.min} max={INPUT_BOUNDS.age.max} value={p.endAge} onChange={(v) => setProfile({ endAge: v })} />
        </div>
      </Group>

      <Group title="소득·물가">
        <div className="grid grid-cols-2 gap-3">
          <NumberField label="연봉(세전)" suffix="원" step={1_000_000} value={p.annualSalary}
            hint={formatKrw(p.annualSalary)} onChange={(v) => setProfile({ annualSalary: v })} />
          <NumberField label="연봉 상승률" kind="percent" value={p.salaryGrowth} onChange={(v) => setProfile({ salaryGrowth: v })} />
          <NumberField label="물가상승률" kind="percent" value={p.inflation} onChange={(v) => setProfile({ inflation: v })} />
          <NumberField label="적립 증액률(연)" kind="percent" value={p.contributionGrowth} onChange={(v) => setProfile({ contributionGrowth: v })} />
          <NumberField label="기타 월소득(실질)" suffix="원" step={100_000} value={p.otherMonthlyIncomeReal}
            hint={`국민연금 등 · ${formatKrw(p.otherMonthlyIncomeReal)}`} onChange={(v) => setProfile({ otherMonthlyIncomeReal: v })} />
          <NumberField label="퇴직소득세 실효세율" kind="percent" value={o.retirementIncomeTaxRate}
            onChange={(v) => setOptions({ retirementIncomeTaxRate: v })} />
        </div>
      </Group>

      <Group title="옵션">
        <Toggle label="실질 금액으로 보기(현재가치)" checked={o.showReal} onChange={(v) => setOptions({ showReal: v })} />
        <Toggle label="분배금 재투자" checked={o.reinvestDistributions} onChange={(v) => setOptions({ reinvestDistributions: v })} />
        <Toggle label="세액공제 환급금 재투자" checked={o.reinvestTaxRefund} onChange={(v) => setOptions({ reinvestTaxRefund: v })}>
          {o.reinvestTaxRefund && (
            <div className="ml-6 flex flex-col gap-1">
              <label className="flex items-center gap-2 text-xs text-[var(--text-secondary)]">
                재투자 대상
                <select
                  className="rounded-md border border-[var(--border)] bg-[var(--surface)] px-2 py-1 text-sm text-[var(--text-primary)]"
                  value={o.refundTargetAccountId ?? ''}
                  onChange={(e) => setOptions({ refundTargetAccountId: e.target.value === '' ? undefined : e.target.value })}
                >
                  <option value="">미지정</option>
                  {accounts.map((a) => (
                    <option key={a.id} value={a.id}>{a.label}</option>
                  ))}
                  {o.refundTargetAccountId !== undefined && !accounts.some((a) => a.id === o.refundTargetAccountId) && (
                    <option value={o.refundTargetAccountId}>{o.refundTargetAccountId} (없는 계좌)</option>
                  )}
                </select>
              </label>
              {o.refundTargetAccountId === undefined && (
                <p className="text-xs text-[var(--text-secondary)]">{REFUND_TARGET_NOTE}</p>
              )}
            </div>
          )}
        </Toggle>
        <Toggle label="해외직투 연 250만 원 공제 활용(매년 이익 실현)" checked={o.harvestUsGainsAnnually}
          onChange={(v) => setOptions({ harvestUsGainsAnnually: v })} />
        <Toggle label="종신형 연금 수령(세율 3.3%)" checked={o.lifeAnnuity} onChange={(v) => setOptions({ lifeAnnuity: v })}>
          {o.lifeAnnuity && <p className="ml-6 text-xs text-[var(--text-secondary)]">⚠ {LIFE_ANNUITY_NOTE}</p>}
        </Toggle>
      </Group>
    </form>
  );
}
