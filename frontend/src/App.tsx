import { useQuery } from '@tanstack/react-query';
import { Component, type ErrorInfo, type ReactNode, useState } from 'react';
import { ArchiveView } from './components/ArchiveView';
import { ModelOpsView } from './components/ModelOpsView';
import { PitchLabView } from './components/PitchLabView';
import { SidebarNav, type StudioView } from './components/SidebarNav';
import { TacticalAnalyzerView } from './components/TacticalAnalyzerView';
import { api } from './lib/api';
import type { SavedExperiment } from './types/api';

class StudioErrorBoundary extends Component<{ children: ReactNode }, { hasError: boolean }> {
  state = { hasError: false };

  static getDerivedStateFromError(): { hasError: boolean } {
    return { hasError: true };
  }

  componentDidCatch(_error: Error, _info: ErrorInfo) {
    // Error handled cleanly via fallback UI
  }

  render() {
    if (this.state.hasError) {
      return (
        <div className="min-h-screen bg-[#070B14] text-slate-200 flex flex-col items-center justify-center p-6 text-center space-y-3">
          <h1 className="text-lg font-bold text-white">화면을 표시하는 중 오류가 발생했습니다</h1>
          <p className="text-xs text-slate-400">새로고침하여 KBO Vision Studio를 다시 시작해 주세요.</p>
          <button
            type="button"
            onClick={() => window.location.reload()}
            className="px-4 py-2 rounded-lg text-xs font-semibold bg-sky-500 text-slate-950 cursor-pointer"
          >
            새로고침
          </button>
        </div>
      );
    }
    return this.props.children;
  }
}

export function App() {
  const [activeView, setActiveView] = useState<StudioView>('tactical');
  const [restoredReport, setRestoredReport] = useState<SavedExperiment | null>(null);

  const { data: health } = useQuery({
    queryKey: ['health'],
    queryFn: api.getHealth,
    refetchInterval: 30_000,
  });

  const { data: experiments = [] } = useQuery({
    queryKey: ['experiments'],
    queryFn: api.getExperiments,
  });

  const handleOpenReport = (report: SavedExperiment) => {
    setRestoredReport(report);
    setActiveView('tactical');
  };

  return (
    <StudioErrorBoundary>
      <div className="min-h-screen bg-[#070B14] text-slate-100 flex flex-col lg:flex-row">
        <SidebarNav
          activeView={activeView}
          onSelectView={setActiveView}
          health={health}
          archiveCount={experiments.length}
        />

        <main className="flex-1 min-w-0 p-4 sm:p-6 lg:p-7 max-w-[1440px]">
          <div className={activeView === 'tactical' ? 'block' : 'hidden'}>
            <TacticalAnalyzerView
              restoredReport={restoredReport}
              onClearRestored={() => setRestoredReport(null)}
            />
          </div>
          <div className={activeView === 'pitch' ? 'block' : 'hidden'}>
            <PitchLabView />
          </div>
          <div className={activeView === 'archive' ? 'block' : 'hidden'}>
            <ArchiveView onOpenReport={handleOpenReport} />
          </div>
          <div className={activeView === 'ops' ? 'block' : 'hidden'}>
            <ModelOpsView health={health} />
          </div>
        </main>
      </div>
    </StudioErrorBoundary>
  );
}
