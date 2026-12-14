import { useId, useState, type ReactNode } from 'react';
import {
  NPS_SOURCES, NPS_START_AGE_TABLE, RECOMMENDATIONS, npsStartAge, recommendedPensionStartAge, type RateRecommendationKey,
} from '../../data/recommendations';
import { INPUT_BOUNDS, type Account, type Options, type Profile } from '../../engine';
import { birthYearOf, manAge } from '../../lib/age';
import { formatKrw, formatPct } from '../../lib/format';
import { NumberField } from './NumberField';
import { RecommendationNote } from './Recommendation';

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
      <label className="touch-target flex cursor-pointer items-start gap-2.5 py-1 text-[0.875rem] leading-snug">
        <input
          type="checkbox"
          className="mt-0.5 shrink-0"
          checked={checked}
          onChange={(e) => onChange(e.target.checked)}
        />
        <span>{label}</span>
      </label>
      {children}
    </div>
  );
}

function Group({ title, children }: { title: string; children: ReactNode }) {
  return (
    <div className="border-t border-[var(--border)] px-4 pt-3 pb-4 first:border-t-0">
      <fieldset className="flex min-w-0 flex-col gap-3">
        <legend className="mb-2.5 text-[0.875rem] font-semibold">{title}</legend>
        {children}
      </fieldset>
    </div>
  );
}

/** 모바일 접힘 상태에서 보여 줄 입력 요약 */
function summary(p: Profile): string {
  return `만 ${p.currentAge}세, ${p.retirementAge}세 은퇴, 연봉 ${formatKrw(p.annualSalary)}`;
}

/** 입력(왼쪽 고정 폭) + 추천 안내(오른쪽, 좁으면 아래) 한 줄 */
function RecRow({ field, note }: { field: ReactNode; note: ReactNode }) {
  return (
    <div className="grid grid-cols-[6.75rem_minmax(0,1fr)] items-start gap-x-3 gap-y-1">
      {field}
      <div className="min-w-0 pt-[1.3rem]">{note}</div>
    </div>
  );
}

function BirthDateField({ p, setProfile }: { p: Profile; setProfile(p: Partial<Profile>): void }) {
  const id = useId();
  const age = p.birthDate ? manAge(p.birthDate, p.startYear, p.startMonth) : null;
  const basis = `${p.startYear}.${p.startMonth}`;
  const hint = p.birthDate === undefined
    ? '생년월일을 넣으면 만 나이를 자동으로 계산합니다.'
    : age === null
      ? `생년월일이 시작 시점(${basis}) 이후 날짜이거나 올바르지 않습니다. 날짜를 확인하세요.`
      : `만 ${age}세 (${basis} 기준)`;
  return (
    <div className="flex min-w-0 flex-col gap-1">
      <label htmlFor={id} className="field-label">생년월일</label>
      <input
        id={id}
        type="date"
        className="field-input"
        min="1900-01-01"
        max={`${p.startYear}-${String(p.startMonth).padStart(2, '0')}-01`}
        value={p.birthDate ?? ''}
        aria-describedby={`${id}-hint`}
        aria-invalid={p.birthDate !== undefined && age === null}
        onChange={(e) => setProfile({ birthDate: e.target.value === '' ? undefined : e.target.value })}
      />
      <span
        id={`${id}-hint`}
        className={p.birthDate !== undefined && age === null ? 'text-[0.8125rem] text-[var(--critical-text)]' : 'field-hint'}
      >
        {hint}
      </span>
    </div>
  );
}

const RATE_FIELDS: { key: RateRecommendationKey; label: string }[] = [
  { key: 'salaryGrowth', label: '연봉 상승률' },
  { key: 'inflation', label: '물가상승률' },
  { key: 'contributionGrowth', label: '적립 증액률(연)' },
  { key: 'retirementIncomeTaxRate', label: '퇴직소득세 실효세율' },
];

/** 국민연금 노령연금 개시 나이(참고): 출생 연도별 표 */
function NpsInfo({ birthDate }: { birthDate?: string }) {
  const year = birthDate ? birthYearOf(birthDate) : null;
  const age = year === null ? null : npsStartAge(year);
  return (
    <div className="flex flex-col gap-0.5">
      {year !== null && age !== null && (
        <p className="text-[var(--text-primary)]">{`${year}년생: 국민연금 노령연금은 만 ${age}세부터(참고 — 수령액은 기타 월소득에 넣으세요).`}</p>
      )}
      <p>
        국민연금 개시 나이(가입 10년 이상):{' '}
        {NPS_START_AGE_TABLE.map((r) => `${r.label} ${r.age}세`).join(', ')}.{' '}
        {NPS_SOURCES.map((u, i) => (
          <a key={u} href={u} target="_blank" rel="noreferrer" className="mr-2">{`출처 ${i + 1}`}</a>
        ))}
      </p>
    </div>
  );
}

export function ProfileForm({ profile: p, options: o, accounts, setProfile, setOptions }: Props) {
  // 모바일(<1024px)에서만 접힌다. 데스크톱은 항상 펼친 sticky 패널.
  const [open, setOpen] = useState(false);
  const bodyId = useId();
  const pensionRec = recommendedPensionStartAge(p.retirementAge);
  return (
    <div className="panel lg:max-h-[calc(100vh-2rem)] lg:overflow-y-auto">
      <div className={`flex items-center justify-between gap-3 border-[var(--border)] px-4 py-3 lg:border-b ${open ? 'border-b' : ''}`}>
        <div className="min-w-0">
          <h3 className="text-[1.0625rem] font-semibold">입력</h3>
          <p className="truncate text-[0.8125rem] text-[var(--text-secondary)] lg:hidden">{summary(p)}</p>
        </div>
        <button
          type="button"
          className="btn btn-sm lg:hidden"
          aria-expanded={open}
          aria-controls={bodyId}
          onClick={() => setOpen((v) => !v)}
        >
          {open ? '접기' : '펼치기'}
        </button>
      </div>
      <form
        id={bodyId}
        className={`${open ? 'block' : 'hidden'} lg:block`}
        aria-label="기본 정보"
        onSubmit={(e) => e.preventDefault()}
      >
        <Group title="나이">
          <BirthDateField p={p} setProfile={setProfile} />
          {p.birthDate === undefined && (
            <div className="w-[6.75rem]">
              <NumberField label="현재 나이" suffix="세" min={INPUT_BOUNDS.age.min} max={INPUT_BOUNDS.age.max} value={p.currentAge} onChange={(v) => setProfile({ currentAge: v })} />
            </div>
          )}
          <RecRow
            field={<NumberField label="은퇴 나이" suffix="세" min={INPUT_BOUNDS.age.min} max={INPUT_BOUNDS.age.max} value={p.retirementAge} onChange={(v) => setProfile({ retirementAge: v })} />}
            note={
              <RecommendationNote
                label="은퇴 나이" value={p.retirementAge} rec={RECOMMENDATIONS.retirementAge} applyText="적용"
                options={[{ text: `추천 ${RECOMMENDATIONS.retirementAge.value}세`, value: RECOMMENDATIONS.retirementAge.value, applyLabel: `은퇴 나이에 추천 ${RECOMMENDATIONS.retirementAge.value}세 적용` }]}
                onApply={(v) => setProfile({ retirementAge: v })}
              />
            }
          />
          <RecRow
            field={<NumberField label="연금 개시 나이" suffix="세" min={INPUT_BOUNDS.age.min} max={INPUT_BOUNDS.age.max} value={p.pensionStartAge} onChange={(v) => setProfile({ pensionStartAge: v })} />}
            note={
              <RecommendationNote
                label="연금 개시 나이" value={p.pensionStartAge} rec={RECOMMENDATIONS.pensionStartAge} applyText="적용"
                options={[{ text: `추천 ${pensionRec}세`, value: pensionRec, applyLabel: `연금 개시 나이에 추천 ${pensionRec}세 적용` }]}
                onApply={(v) => setProfile({ pensionStartAge: v })}
                extra={<NpsInfo birthDate={p.birthDate} />}
              />
            }
          />
          <RecRow
            field={<NumberField label="종료 나이" suffix="세" min={INPUT_BOUNDS.age.min} max={INPUT_BOUNDS.age.max} value={p.endAge} onChange={(v) => setProfile({ endAge: v })} />}
            note={
              <RecommendationNote
                label="종료 나이" value={p.endAge} rec={RECOMMENDATIONS.endAge} applyText="적용"
                options={[
                  { text: `추천 ${RECOMMENDATIONS.endAge.value}세`, value: RECOMMENDATIONS.endAge.value, applyLabel: `종료 나이에 추천 ${RECOMMENDATIONS.endAge.value}세 적용` },
                  { text: `보수적 ${RECOMMENDATIONS.endAge.conservativeValue}세`, value: RECOMMENDATIONS.endAge.conservativeValue!, applyLabel: `종료 나이에 보수적 ${RECOMMENDATIONS.endAge.conservativeValue}세 적용` },
                ]}
                onApply={(v) => setProfile({ endAge: v })}
              />
            }
          />
        </Group>

        <Group title="소득·물가">
          <div className="grid grid-cols-2 items-end gap-x-3 gap-y-3">
            <NumberField label="연봉(세전)" suffix="원" step={1_000_000} value={p.annualSalary}
              onChange={(v) => setProfile({ annualSalary: v })} />
            <NumberField label="기타 월소득(부업·투잡·국민연금 등, 실질)" suffix="원" step={100_000} value={p.otherMonthlyIncomeReal}
              onChange={(v) => setProfile({ otherMonthlyIncomeReal: v })} />
          </div>
          {RATE_FIELDS.map(({ key, label }) => {
            const rec = RECOMMENDATIONS[key];
            const value = key === 'retirementIncomeTaxRate' ? o.retirementIncomeTaxRate : p[key];
            const set = (v: number) => (key === 'retirementIncomeTaxRate' ? setOptions({ retirementIncomeTaxRate: v }) : setProfile({ [key]: v }));
            return (
              <RecRow
                key={key}
                field={<NumberField label={label} kind="percent" value={value} onChange={set} />}
                note={
                  <RecommendationNote
                    label={label} value={value} rec={rec} badge applyText="추천값으로"
                    options={[{ text: `추천 ${formatPct(rec.value, 0)}`, value: rec.value, applyLabel: `${label} 추천값 ${formatPct(rec.value, 0)}로` }]}
                    onApply={set}
                  />
                }
              />
            );
          })}
        </Group>

        <Group title="옵션">
          <div className="flex flex-col gap-1">
            <Toggle label="실질 금액으로 보기(현재가치)" checked={o.showReal} onChange={(v) => setOptions({ showReal: v })} />
            <Toggle label="분배금 재투자" checked={o.reinvestDistributions} onChange={(v) => setOptions({ reinvestDistributions: v })} />
            <Toggle label="세액공제 환급금 재투자" checked={o.reinvestTaxRefund} onChange={(v) => setOptions({ reinvestTaxRefund: v })}>
              {o.reinvestTaxRefund && (
                <div className="mb-1 ml-[1.625rem] flex flex-col gap-1">
                  <label className="flex flex-col gap-1">
                    <span className="field-label">재투자 대상</span>
                    <select
                      className="field-input"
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
                    <p className="field-hint">{REFUND_TARGET_NOTE}</p>
                  )}
                </div>
              )}
            </Toggle>
            <Toggle label="해외직투 연 250만 원 공제 활용(매년 이익 실현)" checked={o.harvestUsGainsAnnually}
              onChange={(v) => setOptions({ harvestUsGainsAnnually: v })} />
            <Toggle label="종신형 연금 수령(세율 3.3%)" checked={o.lifeAnnuity} onChange={(v) => setOptions({ lifeAnnuity: v })}>
              {o.lifeAnnuity && (
                <p className="ml-[1.625rem] flex gap-1.5 text-[0.8125rem] text-[var(--warning-text)]">
                  <span aria-hidden="true">⚠</span>
                  <span>{LIFE_ANNUITY_NOTE}</span>
                </p>
              )}
            </Toggle>
          </div>
        </Group>
      </form>
    </div>
  );
}
