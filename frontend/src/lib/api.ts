import type {
  HealthResponse,
  JobStatusResponse,
  OpsBenchmarksResponse,
  PitchDemoResponse,
  PredictResponse,
  SampleItem,
  SaveExperimentPayload,
  SavedExperiment,
} from '../types/api';

export interface RoleMeta {
  key: string;
  labelKo: string;
  color: string;
  badgeClass: string;
}

export const ROLES: readonly RoleMeta[] = [
  { key: 'pitcher', labelKo: '투수', color: '#10B981', badgeClass: 'border-emerald-500/40 bg-emerald-500/15 text-emerald-300' },
  { key: 'batter', labelKo: '타자', color: '#38BDF8', badgeClass: 'border-sky-500/40 bg-sky-500/15 text-sky-300' },
  { key: 'catcher', labelKo: '포수', color: '#F59E0B', badgeClass: 'border-amber-500/40 bg-amber-500/15 text-amber-300' },
  { key: 'judge', labelKo: '심판', color: '#818CF8', badgeClass: 'border-indigo-500/40 bg-indigo-500/15 text-indigo-300' },
  { key: 'infielder', labelKo: '내야수', color: '#A78BFA', badgeClass: 'border-violet-500/40 bg-violet-500/15 text-violet-300' },
  { key: 'outfielder', labelKo: '외야수', color: '#F472B6', badgeClass: 'border-pink-500/40 bg-pink-500/15 text-pink-300' },
  { key: 'runner', labelKo: '주자', color: '#FB7185', badgeClass: 'border-rose-500/40 bg-rose-500/15 text-rose-300' },
] as const;

export const ROLE_MAP: Record<string, RoleMeta> = Object.fromEntries(
  ROLES.map((role) => [role.key, role]),
);

// Kept in sync with src/kbo_cv/constants.py DEFAULT_UI_ZONES
export const DEFAULT_UI_ZONES: ReadonlyArray<{
  label: string;
  x1: number;
  y1: number;
  x2: number;
  y2: number;
}> = [
  { label: 'Left Player Card', x1: 0.0, y1: 0.2, x2: 0.18, y2: 0.85 },
  { label: 'Top-Left Scorebug', x1: 0.0, y1: 0.0, x2: 0.4, y2: 0.16 },
  { label: 'Bottom-Left Scorebug', x1: 0.0, y1: 0.72, x2: 0.24, y2: 0.99 },
  { label: 'Bottom Ticker', x1: 0.0, y1: 0.9, x2: 1.0, y2: 1.0 },
];

export function formatRoleKo(roleKey: string): string {
  return ROLE_MAP[roleKey]?.labelKo ?? roleKey;
}

export function roleColor(roleKey: string): string {
  return ROLE_MAP[roleKey]?.color ?? '#94A3B8';
}

function extractErrorMessage(data: unknown, fallback: string): string {
  if (!data || typeof data !== 'object' || !('detail' in data)) return fallback;
  const detail = (data as { detail: unknown }).detail;
  if (typeof detail === 'string') return detail;
  if (Array.isArray(detail)) {
    return detail
      .map((item) => {
        if (item && typeof item === 'object' && 'msg' in item) {
          return String((item as { msg: unknown }).msg);
        }
        return JSON.stringify(item);
      })
      .join('; ');
  }
  return fallback;
}

async function fetchJson<T>(url: string, init?: RequestInit): Promise<T> {
  const res = await fetch(url, init);
  const contentType = res.headers.get('content-type') ?? '';
  const data: unknown = contentType.includes('application/json') ? await res.json() : null;
  if (!res.ok) {
    throw new Error(extractErrorMessage(data, `요청 실패 (HTTP ${res.status})`));
  }
  return data as T;
}

export const api = {
  getHealth: () => fetchJson<HealthResponse>('/health'),
  getSamples: () => fetchJson<SampleItem[]>('/api/samples'),
  getExperiments: () => fetchJson<SavedExperiment[]>('/api/experiments'),
  saveExperiment: (payload: SaveExperimentPayload) =>
    fetchJson<SavedExperiment>('/api/experiments', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    }),
  deleteExperiment: async (id: string): Promise<void> => {
    const res = await fetch(`/api/experiments/${encodeURIComponent(id)}`, { method: 'DELETE' });
    if (!res.ok) {
      throw new Error(`삭제 실패 (HTTP ${res.status})`);
    }
  },
  predictImage: async (params: {
    file: File;
    modelVersion?: 'v1' | 'v2';
    conf?: number;
    applyUiMask: boolean;
    applyRoleRefiner: boolean;
  }): Promise<PredictResponse> => {
    const fd = new FormData();
    fd.append('file', params.file);
    fd.append('model_version', params.modelVersion ?? 'v2');
    fd.append('conf', String(params.conf ?? 0.05));
    fd.append('apply_ui_mask', String(params.applyUiMask));
    fd.append('apply_role_refiner', String(params.applyRoleRefiner));
    return fetchJson<PredictResponse>('/api/predict', { method: 'POST', body: fd });
  },
  submitVideoJob: (file: File) => {
    const fd = new FormData();
    fd.append('file', file);
    return fetchJson<JobStatusResponse>('/api/jobs/video', { method: 'POST', body: fd });
  },
  getVideoJob: (jobId: string) =>
    fetchJson<JobStatusResponse>(`/api/jobs/${encodeURIComponent(jobId)}`),
  getPitchDemo: () => fetchJson<PitchDemoResponse>('/api/pitch/demo'),
  getOpsBenchmarks: () => fetchJson<OpsBenchmarksResponse>('/api/ops/benchmarks'),
};
