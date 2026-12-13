// @vitest-environment jsdom
import { act, fireEvent, render, screen, within } from '@testing-library/react';
import { beforeEach, describe, expect, it } from 'vitest';
import { makeEtf } from '../../engine/__tests__/fixtures';
import { useSimStore } from '../../state/store';
import { DividendCalendarTab } from '../tabs/DividendCalendarTab';

beforeEach(() => {
  act(() => useSimStore.getState().resetToDefault());
});

describe('DividendCalendarTab', () => {
  it('renders the title and the grid', () => {
    render(<DividendCalendarTab />);
    expect(screen.getByRole('heading', { name: '배당 캘린더' })).toBeInTheDocument();
    expect(screen.getByRole('table', { name: /분배 월 달력/ })).toBeInTheDocument();
  });

  it('shows 미확인 badge for an unverified-schedule ETF row and not for a verified one', () => {
    act(() => {
      useSimStore.getState().upsertEtf(makeEtf({
        id: 'cal-unverified', name: '미확인배당ETF', distributionFreq: 'monthly', expectedYield: 0.1,
        distributionSchedule: { recordDayRule: '규칙A', payDayRule: '규칙B', asOf: '2026-12-13', verified: false, sources: ['https://example.com/x'] },
      }));
      useSimStore.getState().upsertEtf(makeEtf({
        id: 'cal-verified', name: '확인배당ETF', distributionFreq: 'monthly', expectedYield: 0.1,
        distributionSchedule: { recordDayRule: '규칙A', payDayRule: '규칙B', asOf: '2026-12-13', verified: true, sources: [] },
      }));
    });
    render(<DividendCalendarTab />);
    const grid = screen.getByRole('table', { name: /분배 월 달력/ });
    const bad = within(grid).getByText('미확인배당ETF').closest('tr')!;
    expect(within(bad).getByText('미확인')).toBeInTheDocument();
    const ok = within(grid).getByText('확인배당ETF').closest('tr')!;
    expect(within(ok).queryByText('미확인')).not.toBeInTheDocument();
  });

  it('shows per-account after-tax table for the selected ETF and amount', () => {
    act(() => {
      useSimStore.getState().upsertEtf(makeEtf({ id: 'cal-x', name: '선택ETF', distributionFreq: 'monthly', expectedYield: 0.12 }));
    });
    render(<DividendCalendarTab />);
    fireEvent.change(screen.getByLabelText('ETF'), { target: { value: 'cal-x' } });
    fireEvent.change(screen.getByLabelText(/금액/), { target: { value: '12000000' } });
    const t = screen.getByRole('table', { name: /계좌별 월 세후 수령/ });
    expect(within(t).getByText('일반(국내)')).toBeInTheDocument();
    expect(within(t).getAllByText('101,520원').length).toBeGreaterThan(0);
  });
});
