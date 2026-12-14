// @vitest-environment jsdom
import { useState } from 'react';
import { fireEvent, render, screen, within } from '@testing-library/react';
import { describe, expect, it } from 'vitest';
import { HoldingsEditor } from '../components/HoldingsEditor';
import { ETF_PRESETS } from '../../data/presets';
import type { AccountKind, Etf, HoldingTarget } from '../../engine';

const baseMap = () => new Map(ETF_PRESETS.map((e) => [e.id, e]));
let last: HoldingTarget[] = [];

function Harness({ kind, initial, etfs = baseMap() }: { kind: AccountKind; initial: HoldingTarget[]; etfs?: Map<string, Etf> }) {
  const [h, setH] = useState(initial);
  return <HoldingsEditor kind={kind} holdings={h} etfs={etfs} onChange={(n) => { last = n; setH(n); }} />;
}

const optionTexts = (sel: HTMLElement) => within(sel).getAllByRole('option').map((o) => o.textContent ?? '');
const option = (sel: HTMLElement, text: RegExp) =>
  within(sel).getAllByRole('option').find((o) => text.test(o.textContent ?? '')) as HTMLOptionElement;

describe('HoldingsEditor: 대표 지수 선택', () => {
  it('primary select lists index choices grouped 주식 / 채권·안전 and stores the KR ETF id in a KR account', () => {
    render(<Harness kind="isa" initial={[{ etfId: 'kodex-200', weight: 1 }]} />);
    const sel = screen.getByRole('combobox', { name: '코스피200 종목' });
    const groups = sel.querySelectorAll('optgroup');
    expect([...groups].map((g) => g.label)).toEqual(['주식', '채권·안전']);
    expect(within(groups[0] as HTMLElement).getAllByRole('option').map((o) => (o.textContent ?? '').split(' — ')[0]))
      .toEqual(['나스닥100', 'S&P500', '코스피200', '코스닥150', '미국배당다우존스']);
    fireEvent.change(sel, { target: { value: option(sel, /^S&P500/).value } });
    expect(last).toEqual([{ etfId: 'tiger-us-sp500', weight: 1 }]);
    expect(screen.getByText(/TIGER 미국S&P500 \(360750\)/)).toBeInTheDocument();
  });

  it('stores the US ETF id in 해외직투 and disables choices without a US mapping, with the reason', () => {
    render(<Harness kind="taxable_us" initial={[{ etfId: 'voo', weight: 1 }]} />);
    const sel = screen.getByRole('combobox', { name: 'S&P500 종목' });
    const k200 = option(sel, /^코스피200/);
    expect(k200.disabled).toBe(true);
    expect(k200.textContent).toMatch(/해외직투 계좌용 대표 ETF 없음/);
    expect(option(sel, /^종합채권/).disabled).toBe(true);
    fireEvent.change(sel, { target: { value: option(sel, /^미국채 장기/).value } });
    expect(last).toEqual([{ etfId: 'tlt', weight: 1 }]);
  });

  it('disables a choice whose mapped ETF fails canHold for the account, showing the reason', () => {
    const etfs = baseMap();
    const k = etfs.get('kodex-kosdaq150')!;
    etfs.set(k.id, { ...k, allowedAccounts: ['taxable_kr', 'isa', 'pension_savings'] });
    render(<Harness kind="dc_irp" initial={[{ etfId: 'tiger-us-sp500', weight: 1 }]} etfs={etfs} />);
    const opt = option(screen.getByRole('combobox', { name: 'S&P500 종목' }), /^코스닥150/);
    expect(opt.disabled).toBe(true);
    expect(opt.textContent).toMatch(/허용 계좌 목록/);
  });

  it('a choice already used in another row is disabled', () => {
    render(<Harness kind="taxable_us" initial={[{ etfId: 'voo', weight: 0.7 }, { etfId: 'schd', weight: 0.3 }]} />);
    const first = screen.getByRole('combobox', { name: 'S&P500 종목' });
    const div = option(first, /^미국배당다우존스/);
    expect(div.disabled).toBe(true);
    expect(div.textContent).toMatch(/다른 행에서 선택됨/);
  });

  it('a holding with an unmapped ETF shows the ETF name and stays selected', () => {
    render(<Harness kind="isa" initial={[{ etfId: 'sol-us-dividend-dowjones', weight: 1 }]} />);
    const sel = screen.getByRole('combobox', { name: 'SOL 미국배당다우존스 종목' }) as HTMLSelectElement;
    expect(sel.value).toBe('sol-us-dividend-dowjones');
    expect(sel.selectedOptions[0].textContent).toMatch(/SOL 미국배당다우존스.*직접 선택한 ETF/);
    expect(screen.getByLabelText('SOL 미국배당다우존스 비중')).toBeInTheDocument();
  });

  it('직접 선택(고급) is collapsed by default and lists individual eligible ETFs when opened', () => {
    render(<Harness kind="isa" initial={[{ etfId: 'kodex-200', weight: 1 }]} />);
    const toggle = screen.getByRole('button', { name: '직접 선택(고급)' });
    expect(toggle).toHaveAttribute('aria-expanded', 'false');
    expect(screen.queryByRole('combobox', { name: /ETF 직접 선택/ })).toBeNull();
    fireEvent.click(toggle);
    expect(toggle).toHaveAttribute('aria-expanded', 'true');
    const adv = screen.getByRole('combobox', { name: '코스피200 ETF 직접 선택' });
    expect(optionTexts(adv).some((t) => t.includes('446720'))).toBe(true);
    expect(optionTexts(adv).some((t) => t.includes('VOO'))).toBe(false);
    fireEvent.change(adv, { target: { value: 'sol-us-dividend-dowjones' } });
    expect(last).toEqual([{ etfId: 'sol-us-dividend-dowjones', weight: 1 }]);
  });

  it('adds a row with the first free index choice and keeps the weight-sum check', () => {
    render(<Harness kind="isa" initial={[{ etfId: 'tiger-us-nasdaq100', weight: 1 }]} />);
    fireEvent.click(screen.getByRole('button', { name: '종목 추가' }));
    expect(last).toEqual([{ etfId: 'tiger-us-nasdaq100', weight: 1 }, { etfId: 'tiger-us-sp500', weight: 0 }]);
    fireEvent.change(screen.getByLabelText('S&P500 비중'), { target: { value: '10' } });
    expect(screen.getByText(/110\.0%/)).toBeInTheDocument();
    expect(screen.getByText('(100%가 아님)')).toBeInTheDocument();
  });
});
