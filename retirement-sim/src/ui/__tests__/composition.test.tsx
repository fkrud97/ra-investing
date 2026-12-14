// @vitest-environment jsdom
import { act, fireEvent, render, screen, within } from '@testing-library/react';
import { beforeEach, describe, expect, it } from 'vitest';
import { AccountsTab } from '../tabs/AccountsTab';
import { useSimStore } from '../../state/store';

beforeEach(() => {
  act(() => useSimStore.getState().resetToDefault());
});

const section = () => screen.getByRole('region', { name: '포트폴리오 구성' });

describe('AccountsTab: 구성 도넛', () => {
  it('shows an overall donut weighted by balance + 1 year of contributions with a % legend, and one donut per account', () => {
    render(<AccountsTab />);
    const s = section();
    const overall = within(s).getByRole('figure', { name: /전체/ });
    expect(within(overall).getByText(/1년 후 기준.*가중/)).toBeInTheDocument();
    const legend = within(overall).getByRole('list', { name: '범례' });
    const items = within(legend).getAllByRole('listitem').map((li) => li.textContent);
    // (초기 잔액 + 월 적립액×12) 합 4,820만 기준: 코스피200 360만, S&P500 2,002만, 나스닥100 1,180만 …
    expect(items).toContain('코스피2007.5%');
    expect(items).toContain('S&P50041.5%');
    expect(items).toContain('나스닥10024.5%');
    expect(items).toHaveLength(6);
    const us = within(s).getByRole('figure', { name: '해외직투' });
    expect(within(us).getByText('S&P500')).toBeInTheDocument();
    expect(within(us).getByText('70.0%')).toBeInTheDocument();
    expect(within(s).getAllByRole('figure')).toHaveLength(1 + useSimStore.getState().scenario.accounts.length);
  });

  it('accounts with no balance still count through their contributions', () => {
    act(() => {
      const dc = useSimStore.getState().scenario.accounts.find((a) => a.id === 'dc')!;
      useSimStore.getState().upsertAccount({ ...dc, initialBalance: 0 });
    });
    render(<AccountsTab />);
    const overall = within(section()).getByRole('figure', { name: /전체/ });
    expect(within(overall).getByText(/1년 후 기준/)).toBeInTheDocument();
    expect(within(within(overall).getByRole('list', { name: '범례' })).getAllByRole('listitem')).toHaveLength(6);
  });

  it('offers a 표로 보기 table with every account and the overall shares', () => {
    render(<AccountsTab />);
    const s = section();
    const toggle = within(s).getByRole('button', { name: '표로 보기' });
    fireEvent.click(toggle);
    expect(toggle).toHaveAttribute('aria-expanded', 'true');
    const table = within(s).getByRole('table');
    expect(within(table).getAllByRole('rowheader').map((r) => r.textContent)).toContain('ISA(중개형)');
    expect(within(table).getByText('60.0%')).toBeInTheDocument();
  });

  it('renders the donuts without animation (no recharts animation classes)', () => {
    const { container } = render(<AccountsTab />);
    expect(container.querySelectorAll('.recharts-pie').length).toBeGreaterThan(0);
    expect(container.querySelector('.recharts-pie-sector path[class*="animat"]')).toBeNull();
  });
});
