// @vitest-environment jsdom
import { cloneElement, isValidElement, type ReactElement, type ReactNode } from 'react';
import { act, fireEvent, render, screen, within } from '@testing-library/react';
import { beforeEach, describe, expect, it, vi } from 'vitest';
import App from '../../App';
import { useSimStore } from '../../state/store';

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

const moreButton = () => screen.getByRole('button', { name: '더보기' });

describe('Header', () => {
  it('shows the app name, a purpose line and scenario chips', () => {
    render(<App />);
    // jsdom role lookup also counts the in-page <header>s; the app header is the first one.
    const banner = screen.getAllByRole('banner')[0];
    expect(within(banner).getByRole('heading', { level: 1 })).toHaveTextContent('은퇴 시뮬레이터');
    expect(within(banner).getByText(/계좌 배치/)).toBeInTheDocument();
    const chips = within(banner).getByRole('list', { name: '현재 시나리오 요약' });
    expect(chips).toHaveTextContent('만 35세');
    expect(chips).toHaveTextContent('은퇴 60세');
    expect(chips).toHaveTextContent('월 300만');
    expect(chips).toHaveTextContent('실질');
    act(() => useSimStore.getState().setProfile({ retirementAge: 62 }));
    expect(chips).toHaveTextContent('은퇴 62세');
  });

  it('moves 내보내기/가져오기/초기화 out of the header bar into the 더보기 menu', () => {
    render(<App />);
    expect(screen.queryByRole('button', { name: '내보내기' })).toBeNull();
    const btn = moreButton();
    expect(btn).toHaveAttribute('aria-haspopup', 'menu');
    expect(btn).toHaveAttribute('aria-expanded', 'false');
    fireEvent.click(btn);
    expect(btn).toHaveAttribute('aria-expanded', 'true');
    const menu = screen.getByRole('menu');
    expect(within(menu).getAllByRole('menuitem').map((m) => m.textContent)).toEqual(['내보내기(JSON 백업)', '가져오기', '초기화']);
    expect(screen.getByText('앱 데이터를 지우면 시나리오가 사라집니다. JSON으로 백업해 두세요.')).toBeInTheDocument();
    expect(document.activeElement).toBe(within(menu).getAllByRole('menuitem')[0]);
  });

  it('keyboard: ArrowDown opens and moves, Esc closes and returns focus', () => {
    render(<App />);
    const btn = moreButton();
    btn.focus();
    fireEvent.keyDown(btn, { key: 'ArrowDown' });
    const items = within(screen.getByRole('menu')).getAllByRole('menuitem');
    expect(document.activeElement).toBe(items[0]);
    fireEvent.keyDown(items[0], { key: 'ArrowDown' });
    expect(document.activeElement).toBe(items[1]);
    fireEvent.keyDown(items[1], { key: 'ArrowUp' });
    fireEvent.keyDown(items[0], { key: 'ArrowUp' });
    expect(document.activeElement).toBe(items[2]);
    fireEvent.keyDown(items[2], { key: 'Home' });
    expect(document.activeElement).toBe(items[0]);
    fireEvent.keyDown(items[0], { key: 'End' });
    expect(document.activeElement).toBe(items[2]);
    fireEvent.keyDown(items[2], { key: 'Escape' });
    expect(screen.queryByRole('menu')).toBeNull();
    expect(document.activeElement).toBe(btn);
    expect(btn).toHaveAttribute('aria-expanded', 'false');
  });

  it('click outside closes the menu', () => {
    render(<App />);
    fireEvent.click(moreButton());
    expect(screen.getByRole('menu')).toBeInTheDocument();
    fireEvent.pointerDown(document.body);
    expect(screen.queryByRole('menu')).toBeNull();
  });

  it('초기화 asks for confirmation and resets; 내보내기 downloads JSON', () => {
    const confirm = vi.spyOn(window, 'confirm').mockReturnValue(true);
    act(() => useSimStore.getState().setProfile({ retirementAge: 62 }));
    render(<App />);
    fireEvent.click(moreButton());
    fireEvent.click(screen.getByRole('menuitem', { name: '초기화' }));
    expect(confirm).toHaveBeenCalled();
    expect(useSimStore.getState().scenario.profile.retirementAge).toBe(60);
    expect(screen.queryByRole('menu')).toBeNull();
    confirm.mockRestore();

    const create = vi.fn(() => 'blob:x');
    const revoke = vi.fn();
    Object.assign(URL, { createObjectURL: create, revokeObjectURL: revoke });
    const click = vi.spyOn(HTMLAnchorElement.prototype, 'click').mockImplementation(() => {});
    fireEvent.click(moreButton());
    fireEvent.click(screen.getByRole('menuitem', { name: '내보내기(JSON 백업)' }));
    expect(create).toHaveBeenCalledTimes(1);
    expect(click).toHaveBeenCalledTimes(1);
    expect(document.activeElement).toBe(moreButton());
    click.mockRestore();
  });

  it('가져오기 opens the file picker', () => {
    render(<App />);
    const input = screen.getByLabelText('시나리오 가져오기') as HTMLInputElement;
    const click = vi.spyOn(input, 'click').mockImplementation(() => {});
    fireEvent.click(moreButton());
    fireEvent.click(screen.getByRole('menuitem', { name: '가져오기' }));
    expect(click).toHaveBeenCalledTimes(1);
    expect(screen.queryByRole('menu')).toBeNull();
  });
});
