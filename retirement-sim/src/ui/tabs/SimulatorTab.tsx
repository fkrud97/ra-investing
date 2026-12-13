import type { Etf, Warning } from '../../engine';
import { formatKrw } from '../../lib/format';
import { useMaxWithdrawal, useSimStore, useSimulation } from '../../state/store';
import { AccountAreaChart } from '../components/AccountAreaChart';
import { ComparisonChart } from '../components/ComparisonChart';
import { KpiCard } from '../components/KpiCard';
import { ProfileForm } from '../components/ProfileForm';
import { ErrorList, WarningList } from '../components/WarningList';

function formatAge(age: number): string {
  return `${Number.isInteger(age) ? age : age.toFixed(1)}세`;
}

/** 미검증 ETF 프리셋 사용·미확정 규제 시나리오 경고(UI에서 추가) */
function provenanceWarnings(
  holdingsEtfIds: string[], etfs: Map<string, Etf>, reg: { label: string; confirmed: boolean; note: string },
): Warning[] {
  const out: Warning[] = [];
  const unverified = [...new Set(holdingsEtfIds)]
    .map((id) => etfs.get(id))
    .filter((e): e is Etf => e !== undefined && !e.verified);
  if (unverified.length > 0) {
    out.push({
      code: 'UNVERIFIED_PRESET',
      message: `미검증 ETF 프리셋 사용 중: ${unverified.map((e) => e.name).join(', ')} — 수익률·보수·분배 가정을 직접 확인하세요.`,
    });
  }
  if (!reg.confirmed) {
    out.push({ code: 'UNCONFIRMED_REGULATION', message: `미확정 규제 시나리오 “${reg.label}” 적용 중: ${reg.note}` });
  }
  return out;
}

export function SimulatorTab() {
  const scenario = useSimStore((s) => s.scenario);
  const setProfile = useSimStore((s) => s.setProfile);
  const setOptions = useSimStore((s) => s.setOptions);
  const { result, validation, etfs, regulation } = useSimulation();
  const maxWithdrawal = useMaxWithdrawal();

  const { profile, options, accounts } = scenario;
  const hasErrors = validation.errors.length > 0;
  const { base } = result;
  const showReal = options.showReal;

  const taxAlphaLifetime = showReal ? result.taxAlphaLifetimeReal : result.taxAlphaLifetime;
  const taxAlphaAtRet = showReal ? result.taxAlphaAtRetirementReal : result.taxAlphaAtRetirement;
  const unit = showReal ? '실질' : '명목';

  const warnings = [
    ...(hasErrors ? validation.warnings : base.warnings),
    ...provenanceWarnings(accounts.flatMap((a) => a.holdings.map((h) => h.etfId)), etfs, regulation),
  ];

  return (
    <div className="flex flex-col gap-6">
      <ProfileForm profile={profile} options={options} accounts={accounts} setProfile={setProfile} setOptions={setOptions} />

      <ErrorList errors={validation.errors} />

      <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
        <KpiCard
          label="은퇴 시 세후 실질자산"
          value={hasErrors ? null : formatKrw(base.atRetirement.afterTaxReal)}
          secondary={`명목 ${formatKrw(base.atRetirement.afterTax)} · ${formatAge(profile.retirementAge)} 기준`}
        />
        <KpiCard
          label={`평생 Tax-Alpha (${unit})`}
          value={hasErrors ? null : formatKrw(taxAlphaLifetime)}
          secondary={`은퇴 시점 ${formatKrw(taxAlphaAtRet)}`}
          hint="전액 일반계좌 대비 줄어든 세금 + 환급 (종료 시점 잔여자산 청산세 차이 포함)"
        />
        <KpiCard
          label="월 인출 가능액(실질)"
          value={hasErrors ? null : formatKrw(maxWithdrawal)}
          secondary={`종료 나이(${formatAge(profile.endAge)})까지 유지되는 최대 월액`}
        />
        <KpiCard
          label="자산 고갈 나이"
          value={hasErrors ? null : base.depletionAge === null ? '종료 나이까지 유지' : formatAge(base.depletionAge)}
          secondary={`목표 월 ${formatKrw(options.targetMonthlyWithdrawalReal)}(실질) 인출 기준`}
        />
      </div>

      <ComparisonChart
        base={base}
        allTaxable={result.allTaxable}
        noReinvest={result.noReinvest}
        retirementAge={profile.retirementAge}
        showReal={showReal}
        empty={hasErrors}
      />
      <AccountAreaChart
        result={base}
        accounts={accounts}
        retirementAge={profile.retirementAge}
        showReal={showReal}
        empty={hasErrors}
      />

      <WarningList warnings={warnings} />
    </div>
  );
}
