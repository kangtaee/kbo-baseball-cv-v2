import { Activity, Archive, Cpu, Crosshair, Radio } from 'lucide-react';
import type { HealthResponse } from '../types/api';

export type StudioView = 'tactical' | 'pitch' | 'archive' | 'ops';

interface SidebarNavProps {
  activeView: StudioView;
  onSelectView: (view: StudioView) => void;
  health: HealthResponse | undefined;
  archiveCount: number;
}

const NAV_ITEMS: ReadonlyArray<{
  id: StudioView;
  label: string;
  sublabel: string;
  icon: typeof Crosshair;
}> = [
  { id: 'tactical', label: '중계 전술 분석', sublabel: 'Live Frame HUD', icon: Crosshair },
  { id: 'pitch', label: '투구 메커니즘 랩', sublabel: 'Release & Ghost', icon: Activity },
  { id: 'archive', label: '스카우팅 아카이브', sublabel: 'Saved Reports', icon: Archive },
  { id: 'ops', label: '모델 운영 · 성능', sublabel: 'Ops & Benchmarks', icon: Cpu },
];

export function SidebarNav({ activeView, onSelectView, health, archiveCount }: SidebarNavProps) {
  const mode = health?.v2_mode ?? 'checking';
  const isLiveWeights = mode === 'onnx' || mode === 'pytorch';

  return (
    <aside className="shrink-0 bg-[#0B1221] border-b lg:border-b-0 lg:border-r border-slate-800/90 lg:w-64 lg:min-h-screen flex flex-col">
      {/* Brand */}
      <div className="px-4 py-3.5 lg:px-5 lg:py-5 border-b border-slate-800/80 flex items-center justify-between lg:block">
        <div className="flex items-center gap-2.5">
          <div className="w-8 h-8 rounded-lg bg-gradient-to-br from-sky-400 to-emerald-400 flex items-center justify-center shadow-lg shadow-sky-500/20">
            <Radio className="w-4 h-4 text-slate-950 stroke-[2.5]" />
          </div>
          <div>
            <div className="text-sm font-bold tracking-tight text-white">KBO Vision Studio</div>
            <div className="text-[11px] text-slate-400 font-medium">Pro Broadcast CV Suite</div>
          </div>
        </div>
        <div className="lg:hidden">
          <span
            className={`inline-flex items-center gap-1.5 px-2 py-0.5 rounded-full text-[11px] font-mono border ${
              isLiveWeights
                ? 'border-emerald-500/40 bg-emerald-500/15 text-emerald-300'
                : 'border-amber-500/40 bg-amber-500/15 text-amber-300'
            }`}
          >
            <span className={`w-1.5 h-1.5 rounded-full ${isLiveWeights ? 'bg-emerald-400' : 'bg-amber-400'}`} />
            {mode.toUpperCase()}
          </span>
        </div>
      </div>

      {/* Navigation */}
      <nav
        aria-label="스튜디오 메뉴"
        className="flex lg:flex-col gap-1 p-2.5 lg:p-3 overflow-x-auto lg:overflow-x-visible"
      >
        {NAV_ITEMS.map((item) => {
          const Icon = item.icon;
          const active = activeView === item.id;
          return (
            <button
              key={item.id}
              type="button"
              onClick={() => onSelectView(item.id)}
              className={`group shrink-0 flex items-center gap-3 px-3 py-2.5 rounded-xl text-left transition border cursor-pointer ${
                active
                  ? 'bg-sky-500/12 border-sky-500/40 text-white shadow-inner shadow-sky-500/10'
                  : 'border-transparent text-slate-400 hover:bg-slate-800/60 hover:text-slate-200'
              }`}
            >
              <Icon className={`w-4 h-4 shrink-0 ${active ? 'text-sky-400' : 'text-slate-500 group-hover:text-slate-300'}`} />
              <div className="min-w-0 flex-1">
                <div className="text-xs font-semibold leading-tight whitespace-nowrap flex items-center gap-2">
                  <span>{item.label}</span>
                  {item.id === 'archive' && archiveCount > 0 && (
                    <span className="px-1.5 py-0.5 rounded-full text-[10px] font-mono tabular-nums bg-slate-800 text-sky-300 border border-slate-700">
                      {archiveCount}
                    </span>
                  )}
                </div>
                <div className="hidden lg:block text-[11px] text-slate-500 mt-0.5">{item.sublabel}</div>
              </div>
            </button>
          );
        })}
      </nav>

      {/* Live Engine Card (desktop) */}
      <div className="hidden lg:block mt-auto p-3.5 border-t border-slate-800/80">
        <div className="rounded-xl bg-slate-900/80 border border-slate-800 p-3 space-y-2">
          <div className="flex items-center justify-between">
            <span className="text-[11px] font-medium text-slate-400">추론 엔진 상태</span>
            <span
              className={`inline-flex items-center gap-1.5 px-2 py-0.5 rounded-full text-[10px] font-mono font-semibold border ${
                isLiveWeights
                  ? 'border-emerald-500/40 bg-emerald-500/10 text-emerald-300'
                  : 'border-amber-500/40 bg-amber-500/10 text-amber-300'
              }`}
            >
              <span className={`w-1.5 h-1.5 rounded-full ${isLiveWeights ? 'bg-emerald-400 animate-pulse' : 'bg-amber-400'}`} />
              {isLiveWeights ? 'LIVE' : mode.toUpperCase()}
            </span>
          </div>
          <div className="text-xs font-mono text-slate-200 truncate" title={health?.v2_backend}>
            {health ? health.v2_backend : '연결 확인 중...'}
          </div>
          <div className="flex items-center justify-between text-[11px] text-slate-500">
            <span>Runtime</span>
            <span className="font-mono text-slate-300">{mode.toUpperCase()}</span>
          </div>
        </div>
      </div>
    </aside>
  );
}
