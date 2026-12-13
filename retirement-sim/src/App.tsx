import { useState, type ComponentType } from 'react';
import { Layout, type TabDef } from './ui/Layout';
import { AccountsTab } from './ui/tabs/AccountsTab';
import { DividendCalendarTab } from './ui/tabs/DividendCalendarTab';
import { EtfPresetsTab } from './ui/tabs/EtfPresetsTab';
import { RegulationTab } from './ui/tabs/RegulationTab';
import { SimulatorTab } from './ui/tabs/SimulatorTab';
import { WithdrawalTab } from './ui/tabs/WithdrawalTab';

const TABS: (TabDef & { Component: ComponentType })[] = [
  { id: 'simulator', title: '시뮬레이터', Component: SimulatorTab },
  { id: 'accounts', title: '계좌·포트폴리오', Component: AccountsTab },
  { id: 'withdrawal', title: '인출 계획', Component: WithdrawalTab },
  { id: 'etf-presets', title: 'ETF 프리셋', Component: EtfPresetsTab },
  { id: 'regulation', title: '규제 시나리오', Component: RegulationTab },
  { id: 'dividend-calendar', title: '배당 캘린더', Component: DividendCalendarTab },
];

export default function App() {
  const [activeId, setActiveId] = useState(TABS[0].id);
  const active = TABS.find((t) => t.id === activeId) ?? TABS[0];
  return (
    <Layout tabs={TABS} activeId={active.id} onSelect={setActiveId}>
      <active.Component />
    </Layout>
  );
}
