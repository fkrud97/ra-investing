// @vitest-environment jsdom
import { act, fireEvent, render, screen, within } from '@testing-library/react';
import { beforeEach, describe, expect, it, vi } from 'vitest';
import { AccountsTab } from '../tabs/AccountsTab';
import { useSimStore } from '../../state/store';
import { makeAccount } from '../../lib/accountDefaults';
import { ETF_PRESETS } from '../../data/presets';
import { buildEtfMap } from '../../engine';

beforeEach(() => {
  act(() => useSimStore.getState().resetToDefault());
});

const card = (name: string) => screen.getByRole('region', { name });
/** 개별 ETF 선택은 '직접 선택(고급)'을 펼쳐야 보인다. */
const advancedSelects = (region: HTMLElement) => {
  const toggle = within(region).getByRole('button', { name: '직접 선택(고급)' });
  if (toggle.getAttribute('aria-expanded') !== 'true') fireEvent.click(toggle);
  return within(region).getAllByRole('combobox', { name: /ETF 직접 선택/ });
};
const acct = (id: string) => useSimStore.getState().scenario.accounts.find((a) => a.id === id)!;

describe('AccountsTab', () => {
  it('rejects saving a DC portfolio over the risk cap and keeps the store unchanged', () => {
    render(<AccountsTab />);
    const dc = card('DC형 퇴직연금');
    const before = useSimStore.getState().scenario;
    fireEvent.change(within(dc).getByLabelText('나스닥100 비중'), { target: { value: '80' } });
    fireEvent.click(within(dc).getByRole('button', { name: '저장' }));
    expect(within(dc).getAllByText(/위험자산 한도/).length).toBeGreaterThan(0);
    expect(useSimStore.getState().scenario).toBe(before);
  });

  it('applies the safe alternative (70/30) and then allows saving', () => {
    render(<AccountsTab />);
    const dc = card('DC형 퇴직연금');
    fireEvent.change(within(dc).getByLabelText('나스닥100 비중'), { target: { value: '80' } });
    fireEvent.change(within(dc).getByLabelText('S&P500 비중'), { target: { value: '20' } });
    fireEvent.change(within(dc).getByLabelText('ACE 미국S&P500미국채혼합50액티브 비중'), { target: { value: '0' } });
    fireEvent.click(within(dc).getByRole('button', { name: '안전자산 대체안 적용' }));
    const w = (name: string) => Number((within(dc).getByLabelText(`${name} 비중`) as HTMLInputElement).value);
    expect(w('나스닥100') + w('S&P500')).toBeCloseTo(70, 5);
    expect(w('KODEX CD금리액티브(합성)')).toBeCloseTo(30, 5);
    fireEvent.click(within(dc).getByRole('button', { name: '저장' }));
    const saved = acct('dc');
    expect(saved.holdings.reduce((s, h) => s + h.weight, 0)).toBeCloseTo(1, 9);
    expect(saved.holdings.some((h) => h.etfId === 'kodex-cd-rate-active')).toBe(true);
  });

  it('does not offer VOO (US-listed) in an ISA account ETF select', () => {
    render(<AccountsTab />);
    const isa = card('ISA(중개형)');
    const select = advancedSelects(isa)[0];
    const names = within(select).getAllByRole('option').map((o) => o.textContent ?? '');
    expect(names.some((n) => n.includes('VOO'))).toBe(false);
    expect(names.some((n) => n.includes('069500'))).toBe(true);
    const us = advancedSelects(card('해외직투'))[0];
    expect(within(us).getAllByRole('option').some((o) => (o.textContent ?? '').includes('VOO'))).toBe(true);
    // 대표 지수 선택: ISA의 S&P500은 국내 상장 대표 ETF로 저장된다.
    const primary = within(isa).getAllByRole('combobox', { name: /종목/ })[0];
    fireEvent.change(primary, { target: { value: 'tiger-us-sp500' } });
    fireEvent.click(within(isa).getByRole('button', { name: '저장' }));
    expect(acct('isa').holdings[0].etfId).toBe('tiger-us-sp500');
  });

  it('marks unverified presets with (미확인)', () => {
    render(<AccountsTab />);
    // index 1: SOL(미확인) is the ISA's second row; the first row's select excludes it (no duplicate rows).
    const select = within(card('ISA(중개형)')).getAllByRole('combobox', { name: /종목/ })[1];
    const sol = within(select).getAllByRole('option').find((o) => (o.textContent ?? '').includes('446720'));
    expect(sol?.textContent).toContain('(미확인)');
  });

  it('shows risk bars for DC with a cap marker, none for ISA', () => {
    render(<AccountsTab />);
    const dc = card('DC형 퇴직연금');
    expect(within(dc).getByText('규제 위험자산 비중')).toBeInTheDocument();
    expect(within(dc).getByText('실질 주식 노출')).toBeInTheDocument();
    expect(within(dc).getByText(/한도 70%/)).toBeInTheDocument();
    expect(within(card('ISA(중개형)')).queryByText('규제 위험자산 비중')).toBeNull();
    const ps = card('연금저축펀드');
    expect(within(ps).getByText('규제 위험자산 비중')).toBeInTheDocument();
    expect(within(ps).queryByText(/한도 70%/)).toBeNull();
  });

  it('shows the MIX_RECLASSIFIED text under a stricter mix cap', () => {
    act(() => {
      useSimStore.getState().upsertCustomRegulation({
        id: 'strict', label: 'strict', riskCap: 0.7, safeMixEquityCap: 0.3, tdfAsSafe: true,
        overLimitPolicy: 'blockNewBuys', asOf: '2026-12-13', confirmed: false, note: 'x',
      });
      useSimStore.getState().setRegulationId('strict');
    });
    render(<AccountsTab />);
    expect(within(card('DC형 퇴직연금')).getByText(/위험자산으로 분류됩니다/)).toBeInTheDocument();
  });

  it('adds a new account with a unique id and sensible defaults', () => {
    render(<AccountsTab />);
    fireEvent.change(screen.getByLabelText('계좌 종류'), { target: { value: 'dc_irp' } });
    fireEvent.click(screen.getByRole('button', { name: '계좌 추가' }));
    fireEvent.click(screen.getByRole('button', { name: '계좌 추가' }));
    const added = useSimStore.getState().scenario.accounts.filter((a) => a.id.startsWith('acc-'));
    expect(added.map((a) => a.id)).toEqual(['acc-1', 'acc-2']);
    expect(added[0]).toMatchObject({ kind: 'dc_irp', subtype: 'DC' });
    expect(added[0].employerContributionRate).toBeCloseTo(1 / 12, 9);
  });

  it('new ISA defaults to general, 3-year cycle, toPension into the first pension account', () => {
    render(<AccountsTab />);
    fireEvent.change(screen.getByLabelText('계좌 종류'), { target: { value: 'isa' } });
    fireEvent.click(screen.getByRole('button', { name: '계좌 추가' }));
    expect(acct('acc-1')).toMatchObject({
      isaType: 'general', isaCycleYears: 3, isaMaturityAction: 'toPension', isaMaturityTargetId: 'pension-savings',
    });
  });

  it('confirms before removing a referenced account and clears the references', () => {
    const confirm = vi.spyOn(window, 'confirm').mockReturnValue(true);
    render(<AccountsTab />);
    fireEvent.click(within(card('연금저축펀드')).getByRole('button', { name: '삭제' }));
    expect(confirm).toHaveBeenCalledTimes(1);
    const s = useSimStore.getState().scenario;
    expect(s.accounts.some((a) => a.id === 'pension-savings')).toBe(false);
    expect(s.options.refundTargetAccountId).toBeUndefined();
    expect(s.accounts.find((a) => a.id === 'isa')!.isaMaturityTargetId).toBe('dc'); // falls back to the remaining DC/IRP pension account
    confirm.mockRestore();
  });

  it('keeps the account when the removal is cancelled', () => {
    const confirm = vi.spyOn(window, 'confirm').mockReturnValue(false);
    render(<AccountsTab />);
    fireEvent.click(within(card('연금저축펀드')).getByRole('button', { name: '삭제' }));
    expect(useSimStore.getState().scenario.accounts.some((a) => a.id === 'pension-savings')).toBe(true);
    confirm.mockRestore();
  });

  it('saves edited numeric fields', () => {
    render(<AccountsTab />);
    const kr = card('일반(국내)');
    fireEvent.change(within(kr).getByLabelText('월 적립액'), { target: { value: '450000' } });
    fireEvent.click(within(kr).getByRole('button', { name: '저장' }));
    expect(acct('taxable-kr').monthlyContribution).toBe(450000);
  });

  it('does not remount the card on save: focus stays and 저장됨 is shown', () => {
    render(<AccountsTab />);
    const kr = card('일반(국내)');
    fireEvent.change(within(kr).getByLabelText('월 적립액'), { target: { value: '450000' } });
    const save = within(kr).getByRole('button', { name: '저장' });
    save.focus();
    fireEvent.click(save);
    expect(within(card('일반(국내)')).getByRole('button', { name: '저장' })).toBe(save);
    expect(document.activeElement).toBe(save);
    expect(within(kr).getByText('저장됨')).toBeInTheDocument();
  });

  it('excludes ETFs used in other rows from a row select', () => {
    render(<AccountsTab />);
    const us = card('해외직투');
    const first = advancedSelects(us)[0];
    const texts = within(first).getAllByRole('option').map((o) => o.textContent ?? '');
    expect(texts.some((t) => t.includes('SCHD'))).toBe(false);
    expect(texts.some((t) => t.includes('VOO'))).toBe(true);
  });

  it('maturity action switch picks a valid target and filters the target list', () => {
    render(<AccountsTab />);
    const isa = card('ISA(중개형)');
    fireEvent.change(within(isa).getByLabelText('만기 처리'), { target: { value: 'toTaxable' } });
    const target = within(isa).getByLabelText('만기 이전 대상 계좌') as HTMLSelectElement;
    expect(target.value).toBe('taxable-kr');
    expect(within(target).queryByRole('option', { name: '연금저축펀드' })).toBeNull();
  });

  it('clears a stale ISA target in an unsaved draft when the target account is removed', () => {
    const confirm = vi.spyOn(window, 'confirm').mockReturnValue(true);
    render(<AccountsTab />);
    const isa = card('ISA(중개형)');
    fireEvent.change(within(isa).getByLabelText('월 적립액'), { target: { value: '1' } });
    fireEvent.click(within(card('연금저축펀드')).getByRole('button', { name: '삭제' }));
    expect((within(isa).getByLabelText('만기 이전 대상 계좌') as HTMLSelectElement).value).toBe('');
    confirm.mockRestore();
  });

  it('second row options exclude the first row ETF (and vice versa)', () => {
    render(<AccountsTab />);
    const sels = advancedSelects(card('해외직투'));
    const texts = (el: HTMLElement) => within(el).getAllByRole('option').map((o) => o.textContent ?? '');
    expect(texts(sels[1]).some((t) => t.includes('VOO'))).toBe(false);
    expect(texts(sels[1]).some((t) => t.includes('SCHD'))).toBe(true);
    expect(texts(sels[0]).some((t) => t.includes('SCHD'))).toBe(false);
  });

  it('clears a saved ISA target of the wrong kind so shown and saved values agree', () => {
    act(() => {
      const isa = acct('isa');
      useSimStore.getState().upsertAccount({ ...isa, isaMaturityAction: 'toTaxable', isaMaturityTargetId: 'pension-savings' });
    });
    render(<AccountsTab />);
    const isa = card('ISA(중개형)');
    expect((within(isa).getByLabelText('만기 이전 대상 계좌') as HTMLSelectElement).value).toBe('');
    fireEvent.click(within(isa).getByRole('button', { name: '저장' }));
    expect(acct('isa').isaMaturityTargetId).toBeUndefined();
  });

  it('default holdings fall back to distinct eligible ETFs when default ids are missing', () => {
    const full = buildEtfMap(ETF_PRESETS, useSimStore.getState().scenario);
    const etfs = new Map([...full].filter(([id]) => id !== 'tiger-us-sp500' && id !== 'kodex-cd-rate-active'));
    const acc = makeAccount('dc_irp', [], etfs);
    const ids = acc.holdings.map((h) => h.etfId);
    expect(new Set(ids).size).toBe(ids.length);
    expect(ids.length).toBe(2);
    expect(acc.holdings.reduce((s, h) => s + h.weight, 0)).toBeCloseTo(1, 9);
    const one = makeAccount('dc_irp', [], new Map([...full].slice(0, 1).filter(([, e]) => e.listing === 'KR')));
    expect(new Set(one.holdings.map((h) => h.etfId)).size).toBe(one.holdings.length);
  });
});
