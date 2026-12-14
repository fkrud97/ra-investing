// @vitest-environment jsdom
import { act, fireEvent, render, screen, within } from '@testing-library/react';
import { beforeEach, describe, expect, it } from 'vitest';
import { ProfileForm } from '../components/ProfileForm';
import { useSimStore } from '../../state/store';
import { defaultScenario } from '../../data/defaultScenario';

function Harness() {
  const s = useSimStore((st) => st.scenario);
  const { setProfile, setOptions } = useSimStore.getState();
  return <ProfileForm profile={s.profile} options={s.options} accounts={s.accounts} setProfile={setProfile} setOptions={setOptions} />;
}

const profile = () => useSimStore.getState().scenario.profile;
const options = () => useSimStore.getState().scenario.options;

beforeEach(() => {
  act(() => useSimStore.getState().resetToDefault());
});

describe('ProfileForm: 생년월일', () => {
  it('shows the birth date input first and the derived 만 나이; no 현재 나이 field', () => {
    render(<Harness />);
    const form = screen.getByRole('form', { name: '기본 정보' });
    const date = screen.getByLabelText('생년월일') as HTMLInputElement;
    expect(date.type).toBe('date');
    expect(date.value).toBe('1991-06-15');
    expect(form.querySelector('input')).toBe(date);
    expect(screen.getByText('만 35세 (2027.1 기준)')).toBeInTheDocument();
    expect(screen.queryByLabelText('현재 나이')).toBeNull();
  });

  it('changing the birth date updates currentAge in the store', () => {
    render(<Harness />);
    fireEvent.change(screen.getByLabelText('생년월일'), { target: { value: '1980-03-10' } });
    expect(profile()).toMatchObject({ birthDate: '1980-03-10', currentAge: 46 });
    expect(screen.getByText('만 46세 (2027.1 기준)')).toBeInTheDocument();
  });

  it('a future birth date is reported and does not change the age', () => {
    render(<Harness />);
    fireEvent.change(screen.getByLabelText('생년월일'), { target: { value: '2030-01-01' } });
    expect(profile().currentAge).toBe(35);
    expect(screen.getByText(/시작 시점\(2027\.1\) 이후 날짜/)).toBeInTheDocument();
  });

  it('old data without a birth date shows the 현재 나이 field next to the empty date input', () => {
    act(() => {
      const p = { ...defaultScenario.profile, currentAge: 41 };
      delete p.birthDate;
      useSimStore.getState().replaceScenario({ ...defaultScenario, profile: p });
    });
    render(<Harness />);
    expect((screen.getByLabelText('생년월일') as HTMLInputElement).value).toBe('');
    fireEvent.change(screen.getByLabelText('현재 나이'), { target: { value: '42' } });
    expect(profile().currentAge).toBe(42);
  });
});

describe('ProfileForm: 추천 나이', () => {
  it('shows 추천 60세 with basis under 은퇴 나이; 적용 appears only when the value differs and never auto-applies', () => {
    render(<Harness />);
    const group = screen.getByRole('group', { name: '은퇴 나이 추천' });
    expect(within(group).getByText('추천 60세')).toBeInTheDocument();
    expect(within(group).getByText(/법정 정년 60세/)).toBeInTheDocument();
    expect(within(group).queryByRole('button', { name: /적용/ })).toBeNull();
    fireEvent.change(screen.getByLabelText('은퇴 나이'), { target: { value: '65' } });
    expect(profile().retirementAge).toBe(65);
    expect(profile().pensionStartAge).toBe(60); // 추천(65)으로 자동 변경하지 않는다
    fireEvent.click(within(group).getByRole('button', { name: '은퇴 나이에 추천 60세 적용' }));
    expect(profile().retirementAge).toBe(60);
  });

  it('basis details toggle with aria-expanded (not hover-only) and mention the 65세 bill', () => {
    render(<Harness />);
    const group = screen.getByRole('group', { name: '은퇴 나이 추천' });
    const toggle = within(group).getByRole('button', { name: '은퇴 나이 근거' });
    expect(toggle).toHaveAttribute('aria-expanded', 'false');
    expect(within(group).queryByText(/계류/)).toBeNull();
    fireEvent.click(toggle);
    expect(toggle).toHaveAttribute('aria-expanded', 'true');
    expect(within(group).getByText(/계류/)).toBeInTheDocument();
    expect(within(group).getAllByRole('link').length).toBeGreaterThan(0);
  });

  it('pension start recommendation = max(55, 은퇴 나이) and shows the 국민연금 age for the birth year', () => {
    render(<Harness />);
    const group = screen.getByRole('group', { name: '연금 개시 나이 추천' });
    fireEvent.change(screen.getByLabelText('은퇴 나이'), { target: { value: '50' } });
    expect(within(group).getByText('추천 55세')).toBeInTheDocument();
    fireEvent.click(within(group).getByRole('button', { name: '연금 개시 나이에 추천 55세 적용' }));
    expect(profile().pensionStartAge).toBe(55);
    fireEvent.click(within(group).getByRole('button', { name: '연금 개시 나이 근거' }));
    expect(within(group).getByText(/1991년생.*국민연금.*65세/)).toBeInTheDocument();
  });

  it('end age: 추천 90세 and 보수적 95세 options', () => {
    render(<Harness />);
    const group = screen.getByRole('group', { name: '종료 나이 추천' });
    expect(within(group).getByText('추천 90세')).toBeInTheDocument();
    expect(within(group).getByText(/보수적 95세/)).toBeInTheDocument();
    fireEvent.click(within(group).getByRole('button', { name: '종료 나이에 추천 90세 적용' }));
    expect(profile().endAge).toBe(90);
    fireEvent.click(within(group).getByRole('button', { name: '종료 나이에 보수적 95세 적용' }));
    expect(profile().endAge).toBe(95);
  });
});

describe('ProfileForm: 추천값 배지', () => {
  it('rate shows 추천값(가정) when equal, 직접 입력 + 추천값으로 when changed', () => {
    render(<Harness />);
    const group = screen.getByRole('group', { name: '물가상승률 추천' });
    expect(within(group).getByText('추천값')).toBeInTheDocument();
    expect(within(group).getByText('가정')).toBeInTheDocument();
    expect(within(group).queryByRole('button', { name: /추천값으로/ })).toBeNull();
    fireEvent.change(screen.getByLabelText('물가상승률'), { target: { value: '3' } });
    expect(within(group).getByText('직접 입력')).toBeInTheDocument();
    fireEvent.click(within(group).getByRole('button', { name: '물가상승률 추천값 2%로' }));
    expect(useSimStore.getState().scenario.profile.inflation).toBe(0.02);
  });

  it('every recommended rate has a badge group; 퇴직소득세 writes to options', () => {
    render(<Harness />);
    for (const name of ['물가상승률', '연봉 상승률', '적립 증액률(연)', '퇴직소득세 실효세율']) {
      expect(screen.getByRole('group', { name: `${name} 추천` })).toBeInTheDocument();
    }
    fireEvent.change(screen.getByLabelText('퇴직소득세 실효세율'), { target: { value: '2' } });
    const g = screen.getByRole('group', { name: '퇴직소득세 실효세율 추천' });
    fireEvent.click(within(g).getByRole('button', { name: '퇴직소득세 실효세율 추천값 4%로' }));
    expect(options().retirementIncomeTaxRate).toBe(0.04);
  });

  it('keeps an existing saved value (no overwrite) and labels other income as side jobs etc.', () => {
    act(() => useSimStore.getState().setProfile({ salaryGrowth: 0.05 }));
    render(<Harness />);
    expect(profile().salaryGrowth).toBe(0.05);
    expect(within(screen.getByRole('group', { name: '연봉 상승률 추천' })).getByText('직접 입력')).toBeInTheDocument();
    expect(screen.getByLabelText('기타 월소득(부업·투잡·국민연금 등, 실질)')).toBeInTheDocument();
  });
});
