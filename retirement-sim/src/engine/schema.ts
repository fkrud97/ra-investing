import { z } from 'zod';
import { INPUT_BOUNDS as B, type Range } from './bounds';
import type { Scenario } from './types';

const AccountKindSchema = z.enum(['taxable_kr', 'taxable_us', 'isa', 'pension_savings', 'dc_irp']);
const num = z.number().finite();

/**
 * bounded=true: structure + INPUT_BOUNDS (Import, ETF edit). bounded=false: structure only, used when loading the
 * browser's own saved scenario so an out-of-range value the UI let through is kept and reported by validateScenario
 * (OUT_OF_RANGE, no simulation loop) instead of the whole save being silently discarded.
 */
function buildSchemas(bounded: boolean) {
  const ranged = (r: Range) => (bounded ? num.min(r.min).max(r.max) : num);
  const age = ranged(B.age);
  const rate = ranged(B.rate);
  const fraction = ranged(B.fraction);
  const amount = bounded ? num.min(0) : num;
  const int = (r: Range) => (bounded ? z.number().int().min(r.min).max(r.max) : z.number().int());

  const EtfSchema = z.object({
    id: z.string().min(1),
    name: z.string(),
    ticker: z.string(),
    listing: z.enum(['KR', 'US']),
    category: z.enum(['국내주식', '국내상장해외주식', '커버드콜', '채권혼합', '채권', '금리형', 'TDF', '해외직투']),
    pensionClass: z.enum(['risky', 'safe', 'excluded']),
    equityRatio: fraction,
    taxableGainRatio: fraction,
    allowedAccounts: z.array(AccountKindSchema),
    isTR: z.boolean(),
    distributionFreq: z.enum(['none', 'monthly', 'quarterly', 'semiannual', 'annual']),
    taxFreeRatio: fraction,
    expectedReturn: rate,
    expectedYield: fraction,
    totalFee: fraction,
    isLeveraged: z.boolean(),
    derivativeRiskOver40: z.boolean(),
    isTDF: z.boolean(),
    asOf: z.string(),
    verified: z.boolean(),
    sources: z.array(z.string()),
    notes: z.string().optional(),
    distributionMonths: z.array(z.number().int().min(1).max(12)).optional(),
    distributionSchedule: z
      .object({
        recordDayRule: z.string(),
        payDayRule: z.string(),
        asOf: z.string(),
        verified: z.boolean(),
        sources: z.array(z.string()),
      })
      .optional(),
  });

  const HoldingTargetSchema = z.object({ etfId: z.string(), weight: fraction });

  const AccountSchema = z.object({
    id: z.string().min(1),
    kind: AccountKindSchema,
    label: z.string(),
    subtype: z.enum(['DC', 'IRP']).optional(),
    isaType: z.enum(['general', 'seomin']).optional(),
    initialBalance: amount,
    initialCostBasis: amount.optional(),
    monthlyContribution: amount,
    holdings: z.array(HoldingTargetSchema),
    employerContributionRate: fraction.optional(),
    isaCycleYears: ranged(B.isaCycleYears).optional(),
    isaMaturityAction: z.enum(['toPension', 'toTaxable']).optional(),
    isaMaturityTargetId: z.string().optional(),
    isaElapsedMonths: ranged(B.isaElapsedMonths).optional(),
    initialIsaTaxableIncome: num.optional(),
    initialBucket1: amount.optional(),
    initialBucket2: amount.optional(),
    pensionYearOffset: ranged(B.pensionYearOffset).optional(),
  });

  const ProfileSchema = z.object({
    birthDate: z.string().regex(/^\d{4}-\d{2}-\d{2}$/, 'YYYY-MM-DD 형식이어야 합니다').optional(),
    currentAge: age,
    retirementAge: age,
    pensionStartAge: age,
    endAge: age,
    annualSalary: amount,
    salaryGrowth: rate,
    inflation: rate,
    contributionGrowth: rate,
    otherMonthlyIncomeReal: amount,
    startYear: int(B.startYear),
    startMonth: int(B.startMonth),
  });

  const OptionsSchema = z.object({
    reinvestDistributions: z.boolean(),
    reinvestTaxRefund: z.boolean(),
    refundTargetAccountId: z.string().optional(),
    harvestUsGainsAnnually: z.boolean(),
    lifeAnnuity: z.boolean(),
    retirementIncomeTaxRate: fraction,
    targetMonthlyWithdrawalReal: amount,
    showReal: z.boolean(),
  });

  const RegulationConfigSchema = z.object({
    id: z.string().min(1),
    label: z.string(),
    riskCap: fraction,
    safeMixEquityCap: fraction,
    tdfAsSafe: z.boolean(),
    overLimitPolicy: z.enum(['blockNewBuys', 'forceRebalance']),
    asOf: z.string(),
    confirmed: z.boolean(),
    note: z.string(),
  });

  const ScenarioSchema = z.object({
    schemaVersion: z.literal(1),
    profile: ProfileSchema,
    accounts: z.array(AccountSchema),
    options: OptionsSchema,
    regulationId: z.string(),
    customRegulations: z.array(RegulationConfigSchema),
    customEtfs: z.array(EtfSchema),
    etfOverrides: z.record(z.string(), EtfSchema.partial()),
  });
  return { EtfSchema, ScenarioSchema };
}

const BOUNDED = buildSchemas(true);
const STRUCTURAL = buildSchemas(false);
export const EtfSchema = BOUNDED.EtfSchema;
export const ScenarioSchema = BOUNDED.ScenarioSchema;

// Compile-time check: inferred schema type must be assignable to the domain interface.
type Inferred = z.infer<typeof ScenarioSchema>;
const _assignable = (s: Inferred): Scenario => s;
void _assignable;

export type ParseResult = { ok: true; scenario: Scenario } | { ok: false; error: string };

export function parseScenario(json: unknown, opts: { bounds?: boolean } = {}): ParseResult {
  const schema = opts.bounds === false ? STRUCTURAL.ScenarioSchema : ScenarioSchema;
  const r = schema.safeParse(json);
  if (r.success) return { ok: true, scenario: r.data };
  const error = r.error.issues
    .map((i) => `${i.path.length ? i.path.join('.') : '(root)'}: ${i.message}`)
    .join('; ');
  return { ok: false, error };
}
