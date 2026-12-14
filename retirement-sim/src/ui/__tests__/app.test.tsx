// @vitest-environment jsdom
import { cloneElement, isValidElement, type ReactElement, type ReactNode } from 'react';
import { act, fireEvent, render, screen, within } from '@testing-library/react';
import { beforeEach, describe, expect, it, vi } from 'vitest';
import App from '../../App';
import { useSimStore } from '../../state/store';

// jsdom has no layout: give charts a fixed size instead of ResponsiveContainer.
vi.mock('recharts', async (importOriginal) => {
  const mod = await importOriginal<typeof import('recharts')>();
  return {
    ...mod,
    ResponsiveContainer: ({ children }: { children: ReactNode }) => (
      <div style={{ width: 800, height: 300 }}>
        {isValidElement(children)
          ? cloneElement(children as ReactElement<{ width?: number; height?: number }>, { width: 800, height: 300 })
          : children}
      </div>
    ),
  };
});

beforeEach(() => {
  act(() => useSimStore.getState().resetToDefault());
});

describe('App shell', () => {
  it('renders the simulator dashboard and the six tabs', () => {
    render(<App />);
    expect(screen.getByText('은퇴 시 세후 실질자산')).toBeInTheDocument();
    expect(screen.getAllByText(/Tax-Alpha/).length).toBeGreaterThan(0);
    expect(screen.getByText(/종료 시점 잔여자산 청산세 차이 포함/)).toBeInTheDocument();
    expect(screen.getByText('월 인출 가능액(실질)')).toBeInTheDocument();
    expect(screen.getByText('자산 고갈 나이')).toBeInTheDocument();
    expect(screen.getByRole('tab', { name: '인출 계획' })).toBeInTheDocument();
    const tabs = screen.getAllByRole('tab').map((t) => t.textContent);
    expect(tabs).toEqual(['시뮬레이터', '계좌·포트폴리오', '인출 계획', 'ETF 프리셋', '규제 시나리오', '배당 캘린더']);
    expect(screen.getByRole('tab', { name: '시뮬레이터' })).toHaveAttribute('aria-selected', 'true');
  });

  it('switches tabs and shows the placeholder title', () => {
    render(<App />);
    fireEvent.click(screen.getByRole('tab', { name: '인출 계획' }));
    expect(screen.getByRole('tab', { name: '인출 계획' })).toHaveAttribute('aria-selected', 'true');
    const panel = screen.getByRole('tabpanel');
    expect(within(panel).getByRole('heading', { name: '인출 계획' })).toBeInTheDocument();
    expect(screen.queryByText('은퇴 시 세후 실질자산')).not.toBeInTheDocument();
  });

  it('shows the validation error without crashing when retirement age < current age', () => {
    render(<App />);
    fireEvent.change(screen.getByLabelText('은퇴 나이'), { target: { value: '30' } });
    expect(screen.getByRole('alert')).toHaveTextContent('나이 순서가 올바르지 않습니다');
    expect(screen.getByText('은퇴 시 세후 실질자산')).toBeInTheDocument();
    expect(screen.queryAllByRole('table')).toHaveLength(0);
  });

  it('shows the refund target note when reinvest is on and no target is set', () => {
    act(() => useSimStore.getState().setOptions({ reinvestTaxRefund: true, refundTargetAccountId: undefined }));
    render(<App />);
    expect(screen.getByText('대상 미지정 시 첫 연금계좌로 재투자')).toBeInTheDocument();
  });

  it('shows the life annuity caveat when the life annuity option is on', () => {
    act(() => useSimStore.getState().setOptions({ lifeAnnuity: true }));
    render(<App />);
    expect(
      screen.getAllByText(/연금저축펀드\/IRP는 종신형 선택 불가, 보험사 종신연금 이전 가정/).length,
    ).toBeGreaterThan(0);
  });

  it('offers a table view for each chart', () => {
    render(<App />);
    const toggles = screen.getAllByRole('button', { name: '표로 보기' });
    expect(toggles).toHaveLength(2);
    fireEvent.click(toggles[0]);
    const table = screen.getByRole('table');
    expect(within(table).getByText('절세+재투자')).toBeInTheDocument();
    expect(within(table).getByText('전액 일반')).toBeInTheDocument();
    expect(within(table).getByText('배당 미재투자')).toBeInTheDocument();
  });

  it('shows an error banner when importing a broken file and keeps the state', async () => {
    render(<App />);
    const before = useSimStore.getState().scenario;
    const input = screen.getByLabelText('시나리오 가져오기');
    const file = new File(['{ not json'], 'bad.json', { type: 'application/json' });
    await act(async () => {
      fireEvent.change(input, { target: { files: [file] } });
    });
    expect(await screen.findByText(/가져오기 실패/)).toBeInTheDocument();
    expect(useSimStore.getState().scenario).toBe(before);
  });

  it('returns focus to the 더보기 button after a file is chosen for import', async () => {
    render(<App />);
    const input = screen.getByLabelText('시나리오 가져오기');
    const file = new File(['{ not json'], 'bad.json', { type: 'application/json' });
    await act(async () => {
      fireEvent.change(input, { target: { files: [file] } });
    });
    expect(document.activeElement).toBe(screen.getByRole('button', { name: /더보기/ }));
  });

  it('keeps the save status visible on small screens (not display:none)', () => {
    render(<App />);
    const status = screen.getByText(/자동 저장|저장됨/);
    expect(status.className).not.toMatch(/(^|\s)hidden(\s|$)/);
  });

  it('rejects importing an out-of-range scenario (endAge 1e7) and keeps the state', async () => {
    render(<App />);
    const before = useSimStore.getState().scenario;
    const huge = { ...before, profile: { ...before.profile, endAge: 1e7 } };
    const file = new File([JSON.stringify(huge)], 'huge.json', { type: 'application/json' });
    await act(async () => {
      fireEvent.change(screen.getByLabelText('시나리오 가져오기'), { target: { files: [file] } });
    });
    expect(await screen.findByText(/profile\.endAge/)).toBeInTheDocument();
    expect(useSimStore.getState().scenario).toBe(before);
  });

  it('keeps the main landmark around the tabpanel and only the selected tab has aria-controls', () => {
    render(<App />);
    const main = screen.getByRole('main');
    expect(within(main).getByRole('tabpanel')).toBeInTheDocument();
    const tabs = screen.getAllByRole('tab');
    for (const t of tabs) {
      const sel = t.getAttribute('aria-selected') === 'true';
      if (sel) expect(document.getElementById(t.getAttribute('aria-controls') ?? '')).not.toBeNull();
      else expect(t).not.toHaveAttribute('aria-controls');
    }
  });

  it('shows the error banner when the file cannot be read', async () => {
    render(<App />);
    const file = new File(['x'], 'a.json', { type: 'application/json' });
    Object.defineProperty(file, 'text', { value: () => Promise.reject(new Error('boom')) });
    await act(async () => {
      fireEvent.change(screen.getByLabelText('시나리오 가져오기'), { target: { files: [file] } });
    });
    expect(await screen.findByText(/가져오기 실패/)).toBeInTheDocument();
    expect(screen.getByRole('alert')).toHaveTextContent('boom');
  });
});
