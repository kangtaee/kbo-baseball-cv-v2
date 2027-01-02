import { useQuery } from '@tanstack/react-query';
import { AlertTriangle, CheckCircle2, Cpu, Gauge, Loader2, RefreshCw, ShieldCheck } from 'lucide-react';
import { useState } from 'react';
import { api } from '../lib/api';
import type { HealthResponse } from '../types/api';

type MetricKey = 'map50' | 'mean_precision' | 'mean_recall' | 'missed_fn';

interface ModelOpsViewProps {
  health: HealthResponse | undefined;
}

const METRIC_LABELS: Record<MetricKey, { label: string; isLowerBetter: boolean; max: number }> = {
  map50: { label: 'mAP@50', isLowerBetter: false, max: 1.0 },
  mean_precision: { label: 'Precision', isLowerBetter: false, max: 1.0 },
  mean_recall: { label: 'Recall', isLowerBetter: false, max: 1.0 },
  missed_fn: { label: 'FN (미탐)', isLowerBetter: true, max: 35 },
};

export function ModelOpsView({ health }: ModelOpsViewProps) {
  const [metric, setMetric] = useState<MetricKey>('map50');
  const { data: ops, isLoading, isError, error, refetch } = useQuery({
    queryKey: ['ops-benchmarks'],
    queryFn: api.getOpsBenchmarks,
  });

  if (isError && !ops) {
    return (
      <div className="rounded-2xl bg-[#0B1221] border border-rose-500/40 py-14 text-center space-y-3">
        <AlertTriangle className="w-8 h-8 text-rose-400 mx-auto" />
        <div className="text-sm font-semibold text-rose-200">벤치마크 데이터를 불러오지 못했습니다</div>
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
    );
  }

  if (isLoading || !ops) {
    return (
      <div className="flex items-center justify-center py-20 text-slate-400 gap-2 text-sm">
        <Loader2 className="w-5 h-5 animate-spin text-sky-400" />
        <span>모델 성능 텔레메트리 불러오는 중...</span>
      </div>
    );
  }

  const h = ops.dataset_hygiene;
  const meta = METRIC_LABELS[metric];
  const bestVal = meta.isLowerBetter
    ? Math.min(...ops.ablation.map((a) => a[metric]))
    : Math.max(...ops.ablation.map((a) => a[metric]));

  return (
    <div className="space-y-5">
      <div>
        <h1 className="text-lg sm:text-xl font-bold tracking-tight text-white flex items-center gap-2">
          <span>모델 운영 · 성능</span>
          <span className="px-2 py-0.5 rounded-full text-[11px] font-mono bg-indigo-500/15 text-indigo-300 border border-indigo-500/30">
            TELEMETRY
          </span>
        </h1>
        <p className="text-xs text-slate-400 mt-0.5">
          실서비스 추론 엔진 상태, 데이터 누수 감사 결과, Tesla T4 통제 실험 및 TensorRT 가속 벤치마크
        </p>
      </div>

      {/* Top KPI Cards */}
      <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-3">
        <div className="rounded-xl bg-[#0B1221] border border-slate-800 p-4 space-y-1">
          <div className="flex items-center justify-between text-[11px] text-slate-400">
            <span>활성 추론 엔진</span>
            <Cpu className="w-3.5 h-3.5 text-sky-400" />
          </div>
          <div className="text-lg font-bold font-mono text-white">
            {(health?.v2_mode ?? 'demo').toUpperCase()}
          </div>
          <div className="text-[11px] text-slate-500 truncate">{health?.v2_backend ?? 'checking...'}</div>
        </div>
        <div className="rounded-xl bg-[#0B1221] border border-slate-800 p-4 space-y-1">
          <div className="flex items-center justify-between text-[11px] text-slate-400">
            <span>교차 분할 누수율</span>
            <ShieldCheck className="w-3.5 h-3.5 text-emerald-400" />
          </div>
          <div className="text-lg font-bold font-mono tabular-nums text-emerald-400">
            {h.v2_leakage_pct.toFixed(1)}%
            <span className="text-xs text-slate-500 line-through ml-2">{h.v1_leakage_pct}%</span>
          </div>
          <div className="text-[11px] text-slate-500">{h.atomic_groups}개 원자 그룹 ({h.train_images}/{h.val_images}/{h.test_images})</div>
        </div>
        <div className="rounded-xl bg-[#0B1221] border border-slate-800 p-4 space-y-1">
          <div className="flex items-center justify-between text-[11px] text-slate-400">
            <span>최고 정확도 (RT-DETR-L)</span>
            <CheckCircle2 className="w-3.5 h-3.5 text-sky-400" />
          </div>
          <div className="text-lg font-bold font-mono tabular-nums text-sky-300">0.8499</div>
          <div className="text-[11px] text-slate-500">DS_V2/test mAP@50 · Recall 0.887</div>
        </div>
        <div className="rounded-xl bg-[#0B1221] border border-slate-800 p-4 space-y-1">
          <div className="flex items-center justify-between text-[11px] text-slate-400">
            <span>최고 처리량 (TRT FP16)</span>
            <Gauge className="w-3.5 h-3.5 text-emerald-400" />
          </div>
          <div className="text-lg font-bold font-mono tabular-nums text-emerald-300">119.4 FPS</div>
          <div className="text-[11px] text-slate-500">8.38 ms/frame · Tesla T4 (2.96×)</div>
        </div>
      </div>

      {/* Ablation Section */}
      <div className="rounded-xl bg-[#0B1221] border border-slate-800/90 p-4 space-y-4">
        <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-2">
          <div>
            <h2 className="text-sm font-bold text-white">통제 실험 비교 (DS_V2/test · 49장 · 141 GT)</h2>
            <p className="text-xs text-slate-400">동일한 누수 0% 데이터셋에서 단일 변수 변경으로 50 epoch 학습</p>
          </div>
          <div className="flex flex-wrap gap-1.5">
            {(Object.keys(METRIC_LABELS) as MetricKey[]).map((key) => (
              <button
                key={key}
                type="button"
                onClick={() => setMetric(key)}
                className={`px-2.5 py-1 rounded-lg text-xs font-medium border transition cursor-pointer ${
                  metric === key
                    ? 'bg-sky-500/20 border-sky-400 text-sky-200'
                    : 'bg-slate-900 border-slate-800 text-slate-400 hover:text-slate-200'
                }`}
              >
                {METRIC_LABELS[key].label}
              </button>
            ))}
          </div>
        </div>

        <div className="space-y-3">
          {ops.ablation.map((row) => {
            const val = row[metric];
            const widthPct = Math.max(4, Math.round((val / meta.max) * 100));
            const isBest = val === bestVal;
            return (
              <div key={row.experiment} className="space-y-1">
                <div className="flex flex-wrap items-center justify-between gap-2 text-xs">
                  <span>
                    <span className="font-mono font-semibold text-slate-100">{row.experiment}</span>
                    <span className="text-slate-500 ml-2">{row.description}</span>
                  </span>
                  <span className={`font-mono tabular-nums ${isBest ? 'font-bold text-emerald-300' : 'text-slate-300'}`}>
                    {metric === 'missed_fn' ? `${val}건` : val.toFixed(4)}
                    {isBest ? ' ★' : ''}
                  </span>
                </div>
                <div className="w-full h-3 rounded-full bg-slate-900 border border-slate-800 overflow-hidden">
                  <div
                    className={`h-full rounded-full transition-all duration-300 ${
                      isBest ? 'bg-gradient-to-r from-emerald-400 to-sky-400' : 'bg-sky-500/75'
                    }`}
                    style={{ width: `${widthPct}%` }}
                  />
                </div>
              </div>
            );
          })}
        </div>
      </div>

      {/* Hardware Benchmarks */}
      <div className="rounded-xl bg-[#0B1221] border border-slate-800/90 p-4 space-y-3.5">
        <div>
          <h2 className="text-sm font-bold text-white">런타임 추론 벤치마크 (640×640, batch=1)</h2>
          <p className="text-xs text-slate-400">Warm-up 후 측정된 평균 지연시간 및 처리량(FPS)</p>
        </div>
        <div className="space-y-2.5">
          {ops.benchmarks.map((b) => {
            const pct = Math.max(2, Math.round((b.fps / 125) * 100));
            const isTop = b.runtime === 'TensorRT';
            return (
              <div key={`${b.model_name}-${b.runtime}-${b.device}`} className="space-y-1">
                <div className="flex flex-wrap justify-between gap-2 text-xs">
                  <span className="text-slate-200 font-medium">
                    {b.model_name} · {b.runtime} {b.precision}
                    <span className="text-slate-500 ml-1.5">({b.device})</span>
                  </span>
                  <span className="font-mono tabular-nums text-slate-300">
                    {b.mean_ms.toFixed(2)} ms · <strong className={isTop ? 'text-emerald-300' : 'text-sky-300'}>{b.fps.toFixed(1)} FPS</strong>
                  </span>
                </div>
                <div className="w-full h-2.5 rounded-full bg-slate-900 border border-slate-800 overflow-hidden">
                  <div
                    className={`h-full rounded-full ${isTop ? 'bg-emerald-400' : b.device === 'CPU' ? 'bg-amber-400' : 'bg-sky-500'}`}
                    style={{ width: `${pct}%` }}
                  />
                </div>
              </div>
            );
          })}
        </div>
      </div>
    </div>
  );
}
