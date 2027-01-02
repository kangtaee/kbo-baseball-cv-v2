import { useQuery, useQueryClient } from '@tanstack/react-query';
import { AlertTriangle, Archive, ExternalLink, RefreshCw, Search, Trash2 } from 'lucide-react';
import { useMemo, useState } from 'react';
import { api, formatRoleKo } from '../lib/api';
import type { SavedExperiment } from '../types/api';

interface ArchiveViewProps {
  onOpenReport: (report: SavedExperiment) => void;
}

export function ArchiveView({ onOpenReport }: ArchiveViewProps) {
  const queryClient = useQueryClient();
  const [query, setQuery] = useState('');
  const [deletingId, setDeletingId] = useState<string | null>(null);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);

  const {
    data: reports = [],
    isLoading,
    isFetching,
    isError,
    error,
    refetch,
  } = useQuery({
    queryKey: ['experiments'],
    queryFn: api.getExperiments,
  });

  const filtered = useMemo(() => {
    const q = query.trim().toLowerCase();
    if (!q) return reports;
    return reports.filter(
      (r) =>
        r.original_filename.toLowerCase().includes(q) ||
        r.id.toLowerCase().includes(q) ||
        r.detections.some((d) => formatRoleKo(d.class_name).includes(q) || d.class_name.includes(q)),
    );
  }, [reports, query]);

  const handleDelete = async (id: string) => {
    setDeletingId(id);
    setErrorMsg(null);
    try {
      await api.deleteExperiment(id);
      await queryClient.invalidateQueries({ queryKey: ['experiments'] });
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : '삭제 실패');
    } finally {
      setDeletingId(null);
    }
  };

  const queryErrorText =
    error instanceof Error ? error.message : '저장된 리포트를 불러오지 못했습니다.';

  return (
    <div className="space-y-5">
      <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-3">
        <div>
          <h1 className="text-lg sm:text-xl font-bold tracking-tight text-white flex items-center gap-2">
            <span>스카우팅 아카이브</span>
            <span className="px-2 py-0.5 rounded-full text-[11px] font-mono bg-slate-800 text-slate-300 border border-slate-700">
              {reports.length}건
            </span>
          </h1>
          <p className="text-xs text-slate-400 mt-0.5">
            SQLite에 저장된 중계 장면 분석 리포트를 검색하고 클릭 한 번으로 HUD Canvas에 다시 불러옵니다.
          </p>
        </div>

        <div className="flex items-center gap-2">
          <div className="relative">
            <Search className="w-3.5 h-3.5 text-slate-500 absolute left-3 top-1/2 -translate-y-1/2" />
            <input
              type="text"
              value={query}
              onChange={(e) => setQuery(e.target.value)}
              placeholder="파일명 · 역할 검색..."
              className="pl-8 pr-3 py-2 rounded-lg text-xs bg-[#0B1221] border border-slate-700 text-slate-100 placeholder:text-slate-500 focus:outline-none focus:border-sky-400 w-52"
            />
          </div>
          <button
            type="button"
            onClick={() => void refetch()}
            className="inline-flex items-center gap-1.5 px-3 py-2 rounded-lg text-xs font-medium bg-slate-900 hover:bg-slate-800 text-slate-200 border border-slate-800 transition cursor-pointer"
          >
            <RefreshCw className={`w-3.5 h-3.5 ${isFetching ? 'animate-spin' : ''}`} />
            <span>새로고침</span>
          </button>
        </div>
      </div>

      {(errorMsg || (isError && reports.length > 0)) && (
        <div className="rounded-xl bg-rose-500/10 border border-rose-500/40 px-3.5 py-2 text-xs text-rose-200 flex items-center justify-between gap-2">
          <span className="flex items-center gap-2">
            <AlertTriangle className="w-3.5 h-3.5 text-rose-400 shrink-0" />
            <span>{errorMsg ?? `새로고침 실패: ${queryErrorText} (이전 목록을 유지합니다.)`}</span>
          </span>
          {isError && (
            <button
              type="button"
              onClick={() => void refetch()}
              className="px-2 py-1 rounded bg-rose-500/20 hover:bg-rose-500/30 border border-rose-500/40 text-rose-100 cursor-pointer shrink-0"
            >
              재시도
            </button>
          )}
        </div>
      )}

      {isLoading ? (
        <div className="rounded-2xl bg-[#0B1221] border border-slate-800 py-16 text-center text-xs text-slate-400">
          아카이브 불러오는 중...
        </div>
      ) : isError && reports.length === 0 ? (
        <div className="rounded-2xl bg-[#0B1221] border border-rose-500/40 py-14 text-center space-y-3">
          <AlertTriangle className="w-8 h-8 text-rose-400 mx-auto" />
          <div className="text-sm font-semibold text-rose-200">아카이브를 불러오지 못했습니다</div>
          <div className="text-xs text-slate-400">{queryErrorText}</div>
          <button
            type="button"
            onClick={() => void refetch()}
            className="inline-flex items-center gap-1.5 px-3.5 py-2 rounded-lg text-xs font-semibold bg-slate-800 hover:bg-slate-700 text-slate-100 border border-slate-700 cursor-pointer"
          >
            <RefreshCw className="w-3.5 h-3.5" />
            <span>다시 시도</span>
          </button>
        </div>
      ) : filtered.length === 0 ? (
        <div className="rounded-2xl bg-[#0B1221] border border-dashed border-slate-800 py-16 text-center space-y-2">
          <Archive className="w-8 h-8 text-slate-600 mx-auto" />
          <div className="text-sm font-semibold text-slate-300">저장된 스카우팅 리포트가 없습니다</div>
          <div className="text-xs text-slate-500">
            중계 전술 분석 화면에서 &quot;리포트 저장&quot;을 누르면 이곳에 썸네일 카드로 보관됩니다.
          </div>
        </div>
      ) : (
        <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 gap-4">
          {filtered.map((item) => {
            const roles = Array.from(new Set(item.detections.map((d) => formatRoleKo(d.class_name))));
            const formattedTime = new Date(item.created_at).toLocaleString('ko-KR', {
              month: 'short',
              day: 'numeric',
              hour: '2-digit',
              minute: '2-digit',
            });
            return (
              <div
                key={item.id}
                className="group rounded-xl bg-[#0B1221] border border-slate-800 hover:border-slate-600 overflow-hidden flex flex-col transition"
              >
                <div className="aspect-video bg-slate-950 overflow-hidden relative">
                  <img
                    src={item.image_url}
                    alt={item.original_filename}
                    className="w-full h-full object-cover group-hover:scale-105 transition duration-200"
                  />
                  <span className="absolute top-2 right-2 px-2 py-0.5 rounded-md text-[10px] font-mono font-semibold bg-slate-950/85 border border-emerald-500/40 text-emerald-300">
                    {item.detection_count}명
                  </span>
                </div>
                <div className="p-3.5 space-y-2.5 flex-1 flex flex-col">
                  <div className="flex items-start justify-between gap-2">
                    <div className="min-w-0">
                      <div className="text-xs font-bold text-white truncate">{item.original_filename}</div>
                      <div className="text-[11px] font-mono text-slate-500 mt-0.5">
                        #{item.id.slice(0, 8)} · {formattedTime}
                      </div>
                    </div>
                  </div>
                  <div className="flex flex-wrap gap-1">
                    {roles.slice(0, 5).map((r) => (
                      <span
                        key={r}
                        className="px-1.5 py-0.5 rounded text-[10px] bg-slate-800/90 text-slate-300 border border-slate-700/80"
                      >
                        {r}
                      </span>
                    ))}
                  </div>
                  <div className="mt-auto pt-2 flex items-center gap-2 border-t border-slate-800/80">
                    <button
                      type="button"
                      onClick={() => onOpenReport(item)}
                      className="flex-1 inline-flex items-center justify-center gap-1.5 px-3 py-1.5 rounded-lg text-xs font-semibold bg-sky-500/15 hover:bg-sky-500/25 text-sky-300 border border-sky-500/40 transition cursor-pointer"
                    >
                      <ExternalLink className="w-3 h-3" />
                      <span>장면 열기</span>
                    </button>
                    <button
                      type="button"
                      disabled={deletingId === item.id}
                      onClick={() => void handleDelete(item.id)}
                      className="inline-flex items-center justify-center p-1.5 rounded-lg text-slate-400 hover:text-rose-300 hover:bg-rose-500/15 border border-slate-800 transition cursor-pointer disabled:opacity-40"
                      title="리포트 삭제"
                    >
                      <Trash2 className="w-3.5 h-3.5" />
                    </button>
                  </div>
                </div>
              </div>
            );
          })}
        </div>
      )}
    </div>
  );
}
