import { useQuery } from '@tanstack/react-query';
import {
  Activity,
  AlertTriangle,
  ExternalLink,
  Film,
  Loader2,
  RefreshCw,
  Upload,
} from 'lucide-react';
import { useEffect, useRef, useState } from 'react';
import { api } from '../lib/api';
import type { JobStatusResponse, PitchDemoResponse } from '../types/api';

type MediaMode = 'ghost' | 'dual' | 'snapshot';

function ArmSlotDiagram({ demo }: { demo: PitchDemoResponse }) {
  const relA = demo.clip_a.release;
  const relB = demo.clip_b.release;

  const originX = 110;
  const originY = 175;
  const scale = 58;
  const ax = originX + relA.release_x * scale;
  const ay = originY - relA.release_y * scale;
  const bx = originX + relB.release_x * scale;
  const by = originY - relB.release_y * scale;
  const shX = originX + 0.18 * scale;
  const shY = originY - 0.95 * scale;

  return (
    <div className="rounded-xl bg-[#0B1221] border border-slate-800/90 p-4 space-y-3">
      <div className="flex items-center justify-between">
        <h3 className="text-xs font-bold text-slate-200">릴리스 포인트 · 팔 각도 벡터 (정규화)</h3>
        <span className="text-[11px] font-mono text-slate-400">원점 = 골반 중심 (토르소=1.0)</span>
      </div>
      <svg viewBox="0 0 280 215" className="w-full h-auto rounded-lg bg-[#070B14] border border-slate-800">
        <line x1="20" y1={originY} x2="260" y2={originY} stroke="#1E293B" strokeDasharray="3 3" />
        <line x1={originX} y1="15" x2={originX} y2="200" stroke="#1E293B" strokeDasharray="3 3" />
        <line x1="20" y1={shY} x2="260" y2={shY} stroke="#334155" strokeDasharray="4 4" strokeWidth="1" />
        <text x="24" y={shY - 5} fill="#64748B" fontSize="9">어깨 높이</text>

        <line x1={originX} y1={originY} x2={originX} y2={shY} stroke="#475569" strokeWidth="5" strokeLinecap="round" />
        <circle cx={originX} cy={shY - 14} r="9" fill="#1E293B" stroke="#64748B" strokeWidth="1.5" />
        <circle cx={originX} cy={originY} r="4" fill="#94A3B8" />
        <circle cx={shX} cy={shY} r="4" fill="#E2E8F0" />

        <line x1={shX} y1={shY} x2={ax} y2={ay} stroke="#38BDF8" strokeWidth="3" strokeLinecap="round" />
        <circle cx={ax} cy={ay} r="6.5" fill="#38BDF8" stroke="#070B14" strokeWidth="1.5" />
        <text x={ax - 12} y={ay - 12} textAnchor="end" fill="#7DD3FC" fontSize="10" fontWeight="700">
          A · {relA.arm_slot_deg.toFixed(1)}°
        </text>

        <line x1={shX} y1={shY} x2={bx} y2={by} stroke="#10B981" strokeWidth="3" strokeLinecap="round" />
        <circle cx={bx} cy={by} r="6.5" fill="#10B981" stroke="#070B14" strokeWidth="1.5" />
        <text x={bx + 10} y={by + 4} textAnchor="start" fill="#6EE7B7" fontSize="10" fontWeight="700">
          B · {relB.arm_slot_deg.toFixed(1)}°
        </text>

        <line x1={ax} y1={ay} x2={bx} y2={by} stroke="#FACC15" strokeWidth="1.5" strokeDasharray="2 2" />
      </svg>
    </div>
  );
}

export function PitchLabView() {
  const [mediaMode, setMediaMode] = useState<MediaMode>('ghost');
  const [job, setJob] = useState<JobStatusResponse | null>(null);
  const [isSubmitting, setIsSubmitting] = useState(false);
  const [isRefreshingJob, setIsRefreshingJob] = useState(false);
  const [streamDisconnected, setStreamDisconnected] = useState(false);
  const [jobError, setJobError] = useState<string | null>(null);
  const eventSourceRef = useRef<EventSource | null>(null);
  const videoInputRef = useRef<HTMLInputElement | null>(null);

  const {
    data: demo,
    isLoading,
    isError,
    error,
    refetch,
  } = useQuery({
    queryKey: ['pitch-demo'],
    queryFn: api.getPitchDemo,
  });

  useEffect(() => {
    if (!demo) return;
    if (demo.media.ghost_overlay_url) setMediaMode('ghost');
    else setMediaMode('snapshot');
  }, [demo]);

  useEffect(
    () => () => {
      eventSourceRef.current?.close();
    },
    [],
  );

  const connectJobStream = (jobId: string) => {
    eventSourceRef.current?.close();
    setStreamDisconnected(false);
    const es = new EventSource(`/api/jobs/${encodeURIComponent(jobId)}/events`);
    eventSourceRef.current = es;
    es.onmessage = (evt) => {
      try {
        const payload = JSON.parse(evt.data) as JobStatusResponse & { error?: string };
        if (payload.error) {
          setJobError(payload.error);
          es.close();
          return;
        }
        setStreamDisconnected(false);
        setJob(payload);
        if (payload.status === 'completed' || payload.status === 'failed') {
          es.close();
        }
      } catch {
        setJobError('진행률 이벤트 파싱 오류가 발생했습니다.');
        es.close();
      }
    };
    es.onerror = () => {
      setStreamDisconnected(true);
      es.close();
    };
  };

  const handleVideoUpload = async (file: File) => {
    setIsSubmitting(true);
    setJobError(null);
    setStreamDisconnected(false);
    eventSourceRef.current?.close();
    try {
      const created = await api.submitVideoJob(file);
      setJob(created);
      connectJobStream(created.job_id);
    } catch (err) {
      setJobError(err instanceof Error ? err.message : '영상 작업 등록에 실패했습니다.');
    } finally {
      setIsSubmitting(false);
    }
  };

  const handleRefreshJob = async () => {
    if (!job || isRefreshingJob) return;
    setIsRefreshingJob(true);
    setJobError(null);
    try {
      const latest = await api.getVideoJob(job.job_id);
      setJob(latest);
      if (latest.status === 'queued' || latest.status === 'running') {
        connectJobStream(latest.job_id);
      } else {
        setStreamDisconnected(false);
      }
    } catch (err) {
      setJobError(err instanceof Error ? err.message : '작업 상태 조회에 실패했습니다.');
    } finally {
      setIsRefreshingJob(false);
    }
  };

  const hasGhost = Boolean(demo?.media.ghost_overlay_url);
  const hasDual = Boolean(demo?.media.clip_a_url && demo?.media.clip_b_url);

  return (
    <div className="space-y-5">
      {/* Demo Section */}
      {isError && !demo ? (
        <div className="rounded-2xl bg-[#0B1221] border border-rose-500/40 py-12 px-6 text-center space-y-3">
          <AlertTriangle className="w-8 h-8 text-rose-400 mx-auto" />
          <div className="text-sm font-semibold text-rose-200">투구 분석 데모 데이터를 불러오지 못했습니다</div>
          <div className="text-xs text-slate-400">
            {error instanceof Error ? error.message : '서버 응답 오류'}
          </div>
          <button
            type="button"
            onClick={() => void refetch()}
            className="inline-flex items-center gap-1.5 px-3.5 py-2 rounded-lg text-xs font-semibold bg-slate-800 hover:bg-slate-700 text-slate-100 border border-slate-700 cursor-pointer"
          >
            <RefreshCw className="w-3.5 h-3.5" />
            <span>다시 시도</span>
          </button>
        </div>
      ) : isLoading || !demo ? (
        <div className="flex items-center justify-center py-20 text-slate-400 gap-2 text-sm rounded-2xl bg-[#0B1221] border border-slate-800">
          <Loader2 className="w-5 h-5 animate-spin text-sky-400" />
          <span>투구 메커니즘 데이터 불러오는 중...</span>
        </div>
      ) : (
        <>
          <div className="flex flex-col md:flex-row md:items-center justify-between gap-3">
            <div>
              <h1 className="text-lg sm:text-xl font-bold tracking-tight text-white flex items-center gap-2">
                <span>투구 메커니즘 랩</span>
                <span className="px-2 py-0.5 rounded-full text-[11px] font-mono bg-emerald-500/15 text-emerald-300 border border-emerald-500/30">
                  BIOMECHANICS
                </span>
              </h1>
              <p className="text-xs text-slate-400 mt-0.5">
                {demo.source_title} · {demo.source_channel}
              </p>
            </div>
            {demo.source_url && (
              <a
                href={demo.source_url}
                target="_blank"
                rel="noreferrer"
                className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg text-xs font-medium bg-slate-900 hover:bg-slate-800 text-slate-200 border border-slate-700 transition self-start"
              >
                <ExternalLink className="w-3.5 h-3.5 text-sky-400" />
                <span>원본 경기 영상</span>
              </a>
            )}
          </div>

          <div className="grid grid-cols-2 lg:grid-cols-4 gap-3">
            <div className="rounded-xl bg-[#0B1221] border border-slate-800 p-3.5">
              <div className="text-[11px] text-slate-400">자동 탐지 투구 컷</div>
              <div className="text-xl font-bold font-mono tabular-nums text-white mt-1">
                {demo.total_pitch_segments_found}컷
              </div>
              <div className="text-[11px] text-slate-500 mt-0.5">배경 MSE {demo.background_mse.toFixed(1)}</div>
            </div>
            <div className="rounded-xl bg-[#0B1221] border border-slate-800 p-3.5">
              <div className="text-[11px] text-slate-400">팔 각도 변화 (ΔArm)</div>
              <div className="text-xl font-bold font-mono tabular-nums text-sky-400 mt-1">
                {demo.deltas_b_minus_a.delta_arm_slot_deg > 0 ? '+' : ''}
                {demo.deltas_b_minus_a.delta_arm_slot_deg.toFixed(2)}°
              </div>
              <div className="text-[11px] text-slate-500 mt-0.5">
                {demo.clip_a.release.arm_slot_deg.toFixed(1)}° → {demo.clip_b.release.arm_slot_deg.toFixed(1)}°
              </div>
            </div>
            <div className="rounded-xl bg-[#0B1221] border border-slate-800 p-3.5">
              <div className="text-[11px] text-slate-400">수평 릴리스 편차 (ΔX)</div>
              <div className="text-xl font-bold font-mono tabular-nums text-emerald-400 mt-1">
                {demo.deltas_b_minus_a.delta_release_x > 0 ? '+' : ''}
                {demo.deltas_b_minus_a.delta_release_x.toFixed(2)}
              </div>
              <div className="text-[11px] text-slate-500 mt-0.5">토르소 길이 단위</div>
            </div>
            <div className="rounded-xl bg-[#0B1221] border border-slate-800 p-3.5">
              <div className="text-[11px] text-slate-400">수직 릴리스 편차 (ΔY)</div>
              <div className="text-xl font-bold font-mono tabular-nums text-amber-400 mt-1">
                {demo.deltas_b_minus_a.delta_release_y > 0 ? '+' : ''}
                {demo.deltas_b_minus_a.delta_release_y.toFixed(2)}
              </div>
              <div className="text-[11px] text-slate-500 mt-0.5">
                Δ손목속도 {demo.deltas_b_minus_a.delta_peak_wrist_speed > 0 ? '+' : ''}
                {demo.deltas_b_minus_a.delta_peak_wrist_speed.toFixed(2)}
              </div>
            </div>
          </div>

          <div className="grid grid-cols-1 xl:grid-cols-[minmax(0,1fr)_340px] gap-4">
            <div className="rounded-xl bg-[#0B1221] border border-slate-800/90 p-4 space-y-3 min-w-0">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div className="flex flex-wrap gap-1.5">
                  <button
                    type="button"
                    disabled={!hasGhost}
                    onClick={() => setMediaMode('ghost')}
                    className={`px-3 py-1.5 rounded-lg text-xs font-semibold border transition cursor-pointer disabled:opacity-40 ${
                      mediaMode === 'ghost'
                        ? 'bg-sky-500/20 border-sky-400 text-sky-200'
                        : 'bg-slate-900 border-slate-800 text-slate-400 hover:text-slate-200'
                    }`}
                  >
                    Ghost Overlay (50/50)
                  </button>
                  <button
                    type="button"
                    disabled={!hasDual}
                    onClick={() => setMediaMode('dual')}
                    className={`px-3 py-1.5 rounded-lg text-xs font-semibold border transition cursor-pointer disabled:opacity-40 ${
                      mediaMode === 'dual'
                        ? 'bg-emerald-500/20 border-emerald-400 text-emerald-200'
                        : 'bg-slate-900 border-slate-800 text-slate-400 hover:text-slate-200'
                    }`}
                  >
                    Clip A vs B 동시 재생
                  </button>
                  <button
                    type="button"
                    disabled={!demo.media.comparison_png_url}
                    onClick={() => setMediaMode('snapshot')}
                    className={`px-3 py-1.5 rounded-lg text-xs font-semibold border transition cursor-pointer disabled:opacity-40 ${
                      mediaMode === 'snapshot'
                        ? 'bg-amber-500/20 border-amber-400 text-amber-200'
                        : 'bg-slate-900 border-slate-800 text-slate-400 hover:text-slate-200'
                    }`}
                  >
                    릴리스 3패널 스냅샷
                  </button>
                </div>
                <span className="text-[11px] font-mono text-slate-500">
                  {demo.detector_model} + {demo.pose_model}
                </span>
              </div>

              {mediaMode === 'ghost' && demo.media.ghost_overlay_url && (
                <div className="space-y-2">
                  <video
                    key={demo.media.ghost_overlay_url}
                    src={demo.media.ghost_overlay_url}
                    controls
                    loop
                    muted
                    playsInline
                    className="w-full rounded-lg border border-slate-800 bg-black"
                  />
                  <div className="text-[11px] text-slate-400">
                    릴리스 프레임 기준으로 정렬된 26프레임 50/50 합성 영상 ({demo.clip_a.matchup} ↔ {demo.clip_b.matchup})
                  </div>
                </div>
              )}

              {mediaMode === 'dual' && demo.media.clip_a_url && demo.media.clip_b_url && (
                <div className="grid grid-cols-1 md:grid-cols-2 gap-3">
                  <div className="space-y-1.5">
                    <div className="text-xs font-semibold text-sky-300">
                      {demo.clip_a.label} · {demo.clip_a.matchup}
                    </div>
                    <video
                      src={demo.media.clip_a_url}
                      controls
                      loop
                      muted
                      playsInline
                      className="w-full rounded-lg border border-sky-500/30 bg-black"
                    />
                  </div>
                  <div className="space-y-1.5">
                    <div className="text-xs font-semibold text-emerald-300">
                      {demo.clip_b.label} · {demo.clip_b.matchup}
                    </div>
                    <video
                      src={demo.media.clip_b_url}
                      controls
                      loop
                      muted
                      playsInline
                      className="w-full rounded-lg border border-emerald-500/30 bg-black"
                    />
                  </div>
                </div>
              )}

              {mediaMode === 'snapshot' && demo.media.comparison_png_url && (
                <img
                  src={demo.media.comparison_png_url}
                  alt="Pitch A, Ghost Overlay, Pitch B 릴리스 비교"
                  className="w-full rounded-lg border border-slate-800"
                />
              )}
            </div>

            <div className="space-y-4">
              <ArmSlotDiagram demo={demo} />

              <div className="rounded-xl bg-[#0B1221] border border-slate-800/90 p-4 space-y-2.5 text-xs">
                <div className="font-bold text-slate-200 flex items-center gap-2">
                  <Activity className="w-3.5 h-3.5 text-emerald-400" />
                  <span>클립별 상세 지표</span>
                </div>
                {[demo.clip_a, demo.clip_b].map((clip, idx) => (
                  <div key={clip.label} className="rounded-lg bg-[#070B14] border border-slate-800 p-2.5 space-y-1">
                    <div className={`font-semibold ${idx === 0 ? 'text-sky-300' : 'text-emerald-300'}`}>
                      {clip.label} · {clip.matchup}
                    </div>
                    <div className="grid grid-cols-2 gap-1 font-mono text-[11px] text-slate-400 tabular-nums">
                      <span>릴리스: #{clip.release.release_frame_index} ({clip.release.release_time_sec.toFixed(2)}s)</span>
                      <span>유효포즈: {clip.valid_pose_frames}/{clip.total_frames}</span>
                      <span>arm_slot: {clip.release.arm_slot_deg.toFixed(2)}°</span>
                      <span>속도: {clip.release.peak_wrist_speed.toFixed(1)}</span>
                    </div>
                  </div>
                ))}
              </div>
            </div>
          </div>
        </>
      )}

      {/* Independent Async Video Job Uploader (always accessible) */}
      <div className="rounded-xl bg-[#0B1221] border border-slate-800/90 p-4 space-y-3">
        <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-2">
          <div>
            <h2 className="text-sm font-bold text-white flex items-center gap-2">
              <Film className="w-4 h-4 text-sky-400" />
              <span>신규 투구 영상 업로드 (비동기 SSE 파이프라인)</span>
            </h2>
            <p className="text-xs text-slate-400 mt-0.5">
              MP4 / MOV / AVI / MKV 파일을 올리면 백그라운드 ThreadPool에서 검증·H.264 변환 진행률을 실시간 스트리밍합니다.
            </p>
          </div>
          <input
            ref={videoInputRef}
            type="file"
            accept="video/mp4,video/quicktime,video/x-msvideo,video/x-matroska"
            className="hidden"
            onChange={(e) => {
              const file = e.target.files?.[0];
              if (file) void handleVideoUpload(file);
              e.target.value = '';
            }}
          />
          <button
            type="button"
            disabled={isSubmitting}
            onClick={() => videoInputRef.current?.click()}
            className="inline-flex items-center gap-1.5 px-3.5 py-2 rounded-lg text-xs font-semibold bg-sky-500 hover:bg-sky-400 text-slate-950 transition cursor-pointer disabled:opacity-50 self-start"
          >
            {isSubmitting ? <Loader2 className="w-3.5 h-3.5 animate-spin" /> : <Upload className="w-3.5 h-3.5" />}
            <span>영상 작업 등록</span>
          </button>
        </div>

        {jobError && (
          <div className="text-xs text-rose-300 bg-rose-500/10 border border-rose-500/30 rounded-lg px-3 py-2">
            {jobError}
          </div>
        )}

        {streamDisconnected && job && job.status !== 'completed' && job.status !== 'failed' && (
          <div className="text-xs text-amber-200 bg-amber-500/10 border border-amber-500/40 rounded-lg px-3 py-2 flex items-center justify-between gap-2">
            <span>진행률 스트림 연결이 끊어졌습니다. 백그라운드 작업은 계속 실행 중일 수 있습니다.</span>
            <button
              type="button"
              disabled={isRefreshingJob}
              onClick={() => void handleRefreshJob()}
              className="inline-flex items-center gap-1 px-2.5 py-1 rounded bg-amber-500/20 hover:bg-amber-500/30 border border-amber-500/40 text-amber-100 cursor-pointer shrink-0 disabled:opacity-50"
            >
              <RefreshCw className={`w-3 h-3 ${isRefreshingJob ? 'animate-spin' : ''}`} />
              <span>상태 새로고침</span>
            </button>
          </div>
        )}

        {job && (
          <div className="space-y-2 rounded-lg bg-[#070B14] border border-slate-800 p-3">
            <div className="flex flex-wrap items-center justify-between gap-2 text-xs">
              <span className="font-mono text-slate-200">{job.original_filename}</span>
              <span
                className={`px-2 py-0.5 rounded-full text-[11px] font-mono font-semibold border ${
                  job.status === 'completed'
                    ? 'border-emerald-500/40 bg-emerald-500/15 text-emerald-300'
                    : job.status === 'failed'
                      ? 'border-rose-500/40 bg-rose-500/15 text-rose-300'
                      : 'border-sky-500/40 bg-sky-500/15 text-sky-300'
                }`}
              >
                {job.status.toUpperCase()} · {job.progress}%
              </span>
            </div>
            <div className="w-full h-2 rounded-full bg-slate-800 overflow-hidden">
              <div
                className="h-full bg-gradient-to-r from-sky-400 to-emerald-400 transition-all duration-300"
                style={{ width: `${job.progress}%` }}
              />
            </div>
            <div className="text-[11px] text-slate-400">{job.message}</div>
            {job.video_url && (
              <video
                src={job.video_url}
                controls
                playsInline
                className="w-full max-h-80 rounded-lg border border-slate-800 bg-black mt-2"
              />
            )}
          </div>
        )}
      </div>
    </div>
  );
}
