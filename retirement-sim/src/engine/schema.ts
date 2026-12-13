import { z } from 'zod';
import type { Scenario } from './types';

const AccountKindSchema = z.enum(['taxable_kr', 'taxable_us', 'isa', 'pension_savings', 'dc_irp']);
const num = z.number().finite();

export const EtfSchema = z.object({
  id: z.string().min(1),
  name: z.string(),
  ticker: z.string(),
  listing: z.enum(['KR', 'US']),
  category: z.enum(['국내주식', '국내상장해외주식', '커버드콜', '채권혼합', '채권', '금리형', 'TDF', '해외직투']),
  pensionClass: z.enum(['risky', 'safe', 'excluded']),
  equityRatio: num,
  taxableGainRatio: num,
  allowedAccounts: z.array(AccountKindSchema),
  isTR: z.boolean(),
  distributionFreq: z.enum(['none', 'monthly', 'quarterly', 'semiannual', 'annual']),
  taxFreeRatio: num,
  expectedReturn: num,
  expectedYield: num,
  totalFee: num,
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

const HoldingTargetSchema = z.object({ etfId: z.string(), weight: num });

const AccountSchema = z.object({
  id: z.string().min(1),
  kind: AccountKindSchema,
  label: z.string(),
  subtype: z.enum(['DC', 'IRP']).optional(),
  isaType: z.enum(['general', 'seomin']).optional(),
  initialBalance: num,
  initialCostBasis: num.optional(),
  monthlyContribution: num,
  holdings: z.array(HoldingTargetSchema),
  employerContributionRate: num.optional(),
  isaCycleYears: num.optional(),
  isaMaturityAction: z.enum(['toPension', 'toTaxable']).optional(),
  isaMaturityTargetId: z.string().optional(),
  isaElapsedMonths: num.optional(),
  initialIsaTaxableIncome: num.optional(),
  initialBucket1: num.optional(),
  initialBucket2: num.optional(),
  pensionYearOffset: num.optional(),
});

const ProfileSchema = z.object({
  currentAge: num,
  retirementAge: num,
  pensionStartAge: num,
  endAge: num,
  annualSalary: num,
  salaryGrowth: num,
  inflation: num,
  contributionGrowth: num,
  otherMonthlyIncomeReal: num,
  startYear: num,
  startMonth: num,
});

const OptionsSchema = z.object({
  reinvestDistributions: z.boolean(),
  reinvestTaxRefund: z.boolean(),
  refundTargetAccountId: z.string().optional(),
  harvestUsGainsAnnually: z.boolean(),
  lifeAnnuity: z.boolean(),
  retirementIncomeTaxRate: num,
  targetMonthlyWithdrawalReal: num,
  showReal: z.boolean(),
});

const RegulationConfigSchema = z.object({
  id: z.string().min(1),
  label: z.string(),
  riskCap: num,
  safeMixEquityCap: num,
  tdfAsSafe: z.boolean(),
  overLimitPolicy: z.enum(['blockNewBuys', 'forceRebalance']),
  asOf: z.string(),
  confirmed: z.boolean(),
  note: z.string(),
});

export const ScenarioSchema = z.object({
  schemaVersion: z.literal(1),
  profile: ProfileSchema,
  accounts: z.array(AccountSchema),
  options: OptionsSchema,
  regulationId: z.string(),
  customRegulations: z.array(RegulationConfigSchema),
  customEtfs: z.array(EtfSchema),
  etfOverrides: z.record(z.string(), EtfSchema.partial()),
});

// Compile-time check: inferred schema type must be assignable to the domain interface.
type Inferred = z.infer<typeof ScenarioSchema>;
const _assignable = (s: Inferred): Scenario => s;
void _assignable;

export type ParseResult = { ok: true; scenario: Scenario } | { ok: false; error: string };

export function parseScenario(json: unknown): ParseResult {
  const r = ScenarioSchema.safeParse(json);
  if (r.success) return { ok: true, scenario: r.data };
  const error = r.error.issues
    .map((i) => `${i.path.length ? i.path.join('.') : '(root)'}: ${i.message}`)
    .join('; ');
  return { ok: false, error };
}
