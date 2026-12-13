// @vitest-environment jsdom
import { act, fireEvent, render, screen, within } from '@testing-library/react';
import { beforeEach, describe, expect, it } from 'vitest';
import { WithdrawalTab } from '../tabs/WithdrawalTab';
import { EtfPresetsTab } from '../tabs/EtfPresetsTab';
import { RegulationTab } from '../tabs/RegulationTab';
import { useSimStore } from '../../state/store';
import { ETF_PRESETS } from '../../data/presets';
import { solveMaxWithdrawal } from '../../engine';

beforeEach(() => {
  act(() => useSimStore.getState().resetToDefault());
});

describe('WithdrawalTab', () => {
  it('sets the target to the max sustainable amount rounded down to 10,000 won', () => {
    render(<WithdrawalTab />);
    fireEvent.click(screen.getByRole('button', { name: '최대 지속 가능액으로 설정' }));
    const max = solveMaxWithdrawal(useSimStore.getState().scenario, ETF_PRESETS);
    const expected = Math.floor(max / 10_000) * 10_000;
    expect(useSimStore.getState().scenario.options.targetMonthlyWithdrawalReal).toBe(expected);
    expect((screen.getByLabelText(/목표 실질 월 인출액/) as HTMLInputElement).value).toBe(String(expected));
  });

  it('shows KPIs, the order guide and a yearly table', () => {
    render(<WithdrawalTab />);
    expect(screen.getByText('고갈 나이')).toBeInTheDocument();
    expect(screen.getByText('평균 실효세율')).toBeInTheDocument();
    expect(screen.getByText('총 인출세금(명목)')).toBeInTheDocument();
    expect(screen.getByText(/세액공제 안 받은 원금/)).toBeInTheDocument();
    expect(screen.getByRole('table')).toBeInTheDocument();
  });
});

describe('EtfPresetsTab', () => {
  it('filters by search and resets an edited fee back to the preset value', () => {
    render(<EtfPresetsTab />);
    fireEvent.change(screen.getByLabelText('검색'), { target: { value: 'VOO' } });
    const rows = screen.getAllByRole('row').slice(1);
    expect(rows).toHaveLength(1);
    const voo = ETF_PRESETS.find((e) => e.ticker === 'VOO')!;
    fireEvent.click(within(rows[0]).getByRole('button', { name: /편집/ }));
    const dialog = screen.getByRole('dialog');
    fireEvent.change(within(dialog).getByLabelText('총보수'), { target: { value: '1.5' } });
    fireEvent.click(within(dialog).getByRole('button', { name: '저장' }));
    expect(useSimStore.getState().scenario.etfOverrides[voo.id]?.totalFee).toBeCloseTo(0.015, 9);
    expect(screen.getByText('수정됨')).toBeInTheDocument();
    fireEvent.click(screen.getByRole('button', { name: /원복/ }));
    expect(useSimStore.getState().scenario.etfOverrides[voo.id]).toBeUndefined();
    expect(screen.queryByText('수정됨')).toBeNull();
  });

  it('rejects an invalid edit (blank name) and keeps the store unchanged', () => {
    render(<EtfPresetsTab />);
    fireEvent.change(screen.getByLabelText('검색'), { target: { value: 'VOO' } });
    fireEvent.click(screen.getByRole('button', { name: /편집/ }));
    const before = useSimStore.getState().scenario;
    const dialog = screen.getByRole('dialog');
    fireEvent.change(within(dialog).getByLabelText('ETF 이름'), { target: { value: '' } });
    fireEvent.click(within(dialog).getByRole('button', { name: '저장' }));
    expect(within(dialog).getByRole('alert')).toBeInTheDocument();
    expect(useSimStore.getState().scenario).toBe(before);
  });

  it('adds a custom ETF with an id derived from the ticker', () => {
    render(<EtfPresetsTab />);
    fireEvent.click(screen.getByRole('button', { name: '새 ETF 추가' }));
    const dialog = screen.getByRole('dialog');
    fireEvent.change(within(dialog).getByLabelText('ETF 이름'), { target: { value: '내 ETF' } });
    fireEvent.change(within(dialog).getByLabelText('티커'), { target: { value: 'MYETF' } });
    fireEvent.click(within(dialog).getByRole('button', { name: '저장' }));
    const custom = useSimStore.getState().scenario.customEtfs;
    expect(custom).toHaveLength(1);
    expect(custom[0].id).toBe('custom-myetf');
  });
});

describe('RegulationTab', () => {
  it('shows 미확정 badge and a 2-row comparison when IRP relaxed is selected', () => {
    render(<RegulationTab />);
    expect(screen.getAllByText('미확정').length).toBeGreaterThan(0);
    fireEvent.click(screen.getByLabelText('비교: 현행 (2026.12 기준)'));
    fireEvent.click(screen.getByLabelText('비교: IRP 위험자산 한도 완화 (가정)'));
    const table = screen.getByRole('table', { name: '규제 비교' });
    expect(within(table).getAllByRole('row').slice(1)).toHaveLength(2);
  });

  it('sets the active regulation', () => {
    render(<RegulationTab />);
    fireEvent.change(screen.getByLabelText('현재 적용'), { target: { value: 'irp-relaxed-hypothetical' } });
    expect(useSimStore.getState().scenario.regulationId).toBe('irp-relaxed-hypothetical');
  });

  it('saves a custom regulation', () => {
    render(<RegulationTab />);
    fireEvent.click(screen.getByRole('button', { name: '사용자 정의 규제 추가' }));
    fireEvent.change(screen.getByLabelText('위험자산 한도'), { target: { value: '90' } });
    fireEvent.change(screen.getByLabelText('채권혼합 주식비중 상한'), { target: { value: '0.4' } });
    fireEvent.click(screen.getByRole('button', { name: '규제 저장' }));
    const c = useSimStore.getState().scenario.customRegulations;
    expect(c).toHaveLength(1);
    expect(c[0].riskCap).toBeCloseTo(0.9, 9);
    expect(c[0].safeMixEquityCap).toBe(0.4);
    expect(c[0].confirmed).toBe(false);
  });
});
