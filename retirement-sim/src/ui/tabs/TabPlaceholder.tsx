import { PageHeader } from '../components/PageHeader';

export function TabPlaceholder({ title }: { title: string }) {
  return <PageHeader title={title} description="준비 중입니다." />;
}
