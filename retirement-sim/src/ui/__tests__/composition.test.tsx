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
  it('shows an overall donut weighted by balances with a % legend, and one donut per account', () => {
    render(<AccountsTab />);
    const s = section();
    const overall = within(s).getByRole('figure', { name: /전체/ });
    expect(within(overall).getByText(/초기 잔액.*가중/)).toBeInTheDocument();
    const legend = within(overall).getByRole('list', { name: '범례' });
    const items = within(legend).getAllByRole('listitem').map((li) => li.textContent);
    expect(items).toEqual(['S&P50050.0%', '나스닥10020.0%', 'ACE 미국S&P500미국채혼합50액티브30.0%']);
    const us = within(s).getByRole('figure', { name: '해외직투' });
    expect(within(us).getByText('S&P500')).toBeInTheDocument();
    expect(within(us).getByText('70.0%')).toBeInTheDocument();
    expect(within(s).getAllByRole('figure')).toHaveLength(1 + useSimStore.getState().scenario.accounts.length);
  });

  it('weights by monthly contribution when every balance is 0 and says so', () => {
    act(() => {
      const dc = useSimStore.getState().scenario.accounts.find((a) => a.id === 'dc')!;
      useSimStore.getState().upsertAccount({ ...dc, initialBalance: 0 });
    });
    render(<AccountsTab />);
    const overall = within(section()).getByRole('figure', { name: /전체/ });
    expect(within(overall).getByText(/모든 계좌의 초기 잔액이 0원이라 월 적립액으로 가중/)).toBeInTheDocument();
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
