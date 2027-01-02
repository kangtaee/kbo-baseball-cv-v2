import { useQuery, useQueryClient } from '@tanstack/react-query';
import {
  Download,
  FileJson,
  Layers,
  Loader2,
  Save,
  ShieldAlert,
  SlidersHorizontal,
  Sparkles,
  Upload,
} from 'lucide-react';
import { useEffect, useMemo, useRef, useState } from 'react';
import { api, formatRoleKo, roleColor, ROLES } from '../lib/api';
import type { DetectionItem, PredictResponse, SavedExperiment } from '../types/api';
import { BroadcastCanvas, type BroadcastCanvasHandle } from './BroadcastCanvas';
import { FieldFormationRadar } from './FieldFormationRadar';

interface TacticalAnalyzerViewProps {
  restoredReport: SavedExperiment | null;
  onClearRestored: () => void;
}

export function TacticalAnalyzerView({
  restoredReport,
  onClearRestored,
}: TacticalAnalyzerViewProps) {
  const queryClient = useQueryClient();
  const canvasHandleRef = useRef<BroadcastCanvasHandle | null>(null);
  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const autoLoadedRef = useRef(false);
  const opSeqRef = useRef(0);

  const [prediction, setPrediction] = useState<PredictResponse | null>(null);
  const [confThreshold, setConfThreshold] = useState(0.25);
  const [enabledClasses, setEnabledClasses] = useState<Set<string>>(
    () => new Set(ROLES.map((r) => r.key)),
  );
  const [applyUiMask, setApplyUiMask] = useState(false);
  const [applyRoleRefiner, setApplyRoleRefiner] = useState(true);
  const [showUiZones, setShowUiZones] = useState(false);
  const [selectedIndex, setSelectedIndex] = useState<number | null>(null);
  const [isPredicting, setIsPredicting] = useState(false);
  const [isSaving, setIsSaving] = useState(false);
  const [isDragging, setIsDragging] = useState(false);
  const [statusMessage, setStatusMessage] = useState<string | null>(null);
  const [errorMessage, setErrorMessage] = useState<string | null>(null);
  const [activeSampleName, setActiveSampleName] = useState<string | null>(null);
  const [savedId, setSavedId] = useState<string | null>(null);

  const { data: samples = [] } = useQuery({
    queryKey: ['samples'],
    queryFn: api.getSamples,
  });

  const runPrediction = async (file: File, sampleName?: string, seqOverride?: number) => {
    const seq = seqOverride ?? ++opSeqRef.current;
    setIsPredicting(true);
    setErrorMessage(null);
    setSelectedIndex(null);
    setStatusMessage(`${file.name} 분석 중...`);
    setActiveSampleName(sampleName ?? null);

    try {
      const res = await api.predictImage({
        file,
        modelVersion: 'v2',
        conf: 0.05,
        applyUiMask,
        applyRoleRefiner,
      });
      if (seq !== opSeqRef.current) return;
      setPrediction(res);
      setStatusMessage(
        `${res.original_filename} · ${res.detections.length}명 탐지 · ${res.inference_ms.toFixed(0)}ms`,
      );
    } catch (err) {
      if (seq !== opSeqRef.current) return;
      setErrorMessage(err instanceof Error ? err.message : '추론 요청에 실패했습니다.');
      setStatusMessage(null);
    } finally {
      if (seq === opSeqRef.current) {
        setIsPredicting(false);
      }
    }
  };

  const handleSampleClick = async (name: string, url: string) => {
    const seq = ++opSeqRef.current;
    setIsPredicting(true);
    setErrorMessage(null);
    setActiveSampleName(name);
    setStatusMessage(`${name} 불러오는 중...`);
    try {
      const res = await fetch(url);
      if (!res.ok) throw new Error(`샘플 이미지 로드 실패 (HTTP ${res.status})`);
      const blob = await res.blob();
      if (seq !== opSeqRef.current) return;
      const file = new File([blob], name, { type: blob.type || 'image/png' });
      await runPrediction(file, name, seq);
    } catch (err) {
      if (seq !== opSeqRef.current) return;
      setErrorMessage(err instanceof Error ? err.message : '샘플 로드 실패');
      setIsPredicting(false);
    }
  };

  // Restore saved report when opened from Archive
  useEffect(() => {
    if (!restoredReport) return;
    opSeqRef.current += 1;
    setIsPredicting(false);
    setPrediction({
      id: restoredReport.id,
      original_filename: restoredReport.original_filename,
      image_url: restoredReport.image_url,
      model_version: restoredReport.model_version === 'v1' ? 'v1' : 'v2',
      backend_name: 'archive',
      backend_mode: 'saved',
      width: 0,
      height: 0,
      ui_mask_applied: false,
      role_refiner_applied: false,
      inference_ms: 0,
      detections: restoredReport.detections,
    });
    setSelectedIndex(null);
    setSavedId(restoredReport.id);
    setActiveSampleName(null);
    setStatusMessage(`아카이브 리포트 복원: ${restoredReport.original_filename}`);
    setErrorMessage(null);
    onClearRestored();
  }, [restoredReport, onClearRestored]);

  // Auto-analyze the first sample frame on initial load so the studio feels alive immediately
  useEffect(() => {
    if (autoLoadedRef.current || restoredReport || prediction || samples.length === 0) return;
    autoLoadedRef.current = true;
    const first = samples[0];
    void handleSampleClick(first.name, first.url);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [samples, prediction, restoredReport]);

  const detections = prediction?.detections ?? [];

  const filteredDetections = useMemo(
    () =>
      detections.filter(
        (d) => d.confidence >= confThreshold && enabledClasses.has(d.class_name),
      ),
    [detections, confThreshold, enabledClasses],
  );

  const roleCounts = useMemo(() => {
    const counts: Record<string, number> = {};
    detections.forEach((d) => {
      if (d.confidence >= confThreshold) {
        counts[d.class_name] = (counts[d.class_name] ?? 0) + 1;
      }
    });
    return counts;
  }, [detections, confThreshold]);

  const selectedDet: DetectionItem | null =
    selectedIndex !== null ? detections[selectedIndex] ?? null : null;

  const toggleClass = (key: string) => {
    setEnabledClasses((prev) => {
      const next = new Set(prev);
      if (next.has(key)) next.delete(key);
      else next.add(key);
      return next;
    });
  };

  const isCurrentSaved = Boolean(prediction && savedId === prediction.id);

  const handleSave = async () => {
    if (!prediction || isSaving || isPredicting || isCurrentSaved) return;
    const target = prediction;
    setIsSaving(true);
    setErrorMessage(null);
    try {
      await api.saveExperiment({
        id: target.id,
        original_filename: target.original_filename,
        image_url: target.image_url,
        model_version: target.model_version,
        detections: target.detections,
      });
      setSavedId(target.id);
      setStatusMessage(`리포트 저장 완료 (${target.original_filename})`);
      await queryClient.invalidateQueries({ queryKey: ['experiments'] });
    } catch (err) {
      setErrorMessage(err instanceof Error ? err.message : '리포트 저장에 실패했습니다.');
    } finally {
      setIsSaving(false);
    }
  };

  const handleExportJson = () => {
    if (!prediction) return;
    const payload =
      prediction.backend_mode === 'saved'
        ? {
            id: prediction.id,
            original_filename: prediction.original_filename,
            image_url: prediction.image_url,
            model_version: prediction.model_version,
            backend_mode: prediction.backend_mode,
            detections: prediction.detections,
            exported_detections: filteredDetections,
          }
        : { ...prediction, exported_detections: filteredDetections };
    const blob = new Blob([JSON.stringify(payload, null, 2)], { type: 'application/json' });
    const url = URL.createObjectURL(blob);
    const link = document.createElement('a');
    link.href = url;
    link.download = `${prediction.original_filename.replace(/\.[^.]+$/, '')}_report.json`;
    link.click();
    URL.revokeObjectURL(url);
  };

  const handleDrop = (e: React.DragEvent) => {
    e.preventDefault();
    setIsDragging(false);
    const file = e.dataTransfer.files?.[0];
    if (file) {
      autoLoadedRef.current = true;
      void runPrediction(file);
    }
  };

  return (
    <div className="space-y-5">
      {/* Top Action Header */}
      <div className="flex flex-col md:flex-row md:items-center justify-between gap-3">
        <div>
          <h1 className="text-lg sm:text-xl font-bold tracking-tight text-white flex items-center gap-2">
            <span>중계 전술 분석</span>
            <span className="px-2 py-0.5 rounded-full text-[11px] font-mono bg-sky-500/15 text-sky-300 border border-sky-500/30">
              LIVE HUD
            </span>
          </h1>
          <p className="text-xs text-slate-400 mt-0.5">
            KBO 중계 프레임에서 7개 역할(투수·타자·포수·심판·내야수·외야수·주자)을 실시간 탐지하고 전술 배치 리포트로 저장합니다.
          </p>
        </div>

        <div className="flex flex-wrap lg:flex-nowrap items-center gap-2 shrink-0">
          <input
            ref={fileInputRef}
            type="file"
            accept="image/png,image/jpeg,image/webp"
            className="hidden"
            onChange={(e) => {
              const file = e.target.files?.[0];
              if (file) void runPrediction(file);
              e.target.value = '';
            }}
          />
          <button
            type="button"
            onClick={() => fileInputRef.current?.click()}
            disabled={isPredicting}
            className="inline-flex items-center gap-1.5 px-3 py-2 rounded-lg text-xs font-semibold whitespace-nowrap bg-slate-800 hover:bg-slate-700 text-slate-100 border border-slate-700 transition cursor-pointer disabled:opacity-50"
          >
            <Upload className="w-3.5 h-3.5 text-sky-400" />
            <span>이미지 업로드</span>
          </button>
          <button
            type="button"
            onClick={() => prediction && canvasHandleRef.current?.exportPng(prediction.original_filename)}
            disabled={!prediction}
            className="inline-flex items-center gap-1.5 px-3 py-2 rounded-lg text-xs font-medium whitespace-nowrap bg-slate-900 hover:bg-slate-800 text-slate-200 border border-slate-800 transition cursor-pointer disabled:opacity-40"
          >
            <Download className="w-3.5 h-3.5" />
            <span>HUD PNG</span>
          </button>
          <button
            type="button"
            onClick={handleExportJson}
            disabled={!prediction}
            className="inline-flex items-center gap-1.5 px-3 py-2 rounded-lg text-xs font-medium whitespace-nowrap bg-slate-900 hover:bg-slate-800 text-slate-200 border border-slate-800 transition cursor-pointer disabled:opacity-40"
          >
            <FileJson className="w-3.5 h-3.5" />
            <span>JSON</span>
          </button>
          <button
            type="button"
            onClick={handleSave}
            disabled={!prediction || isPredicting || isSaving || isCurrentSaved}
            className="inline-flex items-center gap-1.5 px-3.5 py-2 rounded-lg text-xs font-semibold whitespace-nowrap bg-emerald-500 hover:bg-emerald-400 text-slate-950 transition cursor-pointer disabled:opacity-45"
          >
            {isSaving ? <Loader2 className="w-3.5 h-3.5 animate-spin" /> : <Save className="w-3.5 h-3.5" />}
            <span>{isCurrentSaved ? '저장됨' : '리포트 저장'}</span>
          </button>
        </div>
      </div>

      {/* Main Split Workspace */}
      <div className="grid grid-cols-1 xl:grid-cols-[minmax(0,1fr)_320px] gap-4">
        {/* Left: Broadcast Stage + Thumbnails */}
        <div className="space-y-4 min-w-0">
          <div
            onDragOver={(e) => {
              e.preventDefault();
              setIsDragging(true);
            }}
            onDragLeave={() => setIsDragging(false)}
            onDrop={handleDrop}
            className={`relative rounded-2xl transition ${isDragging ? 'ring-2 ring-sky-400 ring-offset-2 ring-offset-[#070B14]' : ''}`}
          >
            <BroadcastCanvas
              ref={canvasHandleRef}
              imageUrl={prediction?.image_url ?? null}
              detections={detections}
              confThreshold={confThreshold}
              enabledClasses={enabledClasses}
              showUiZones={showUiZones}
              selectedIndex={selectedIndex}
              onSelectDetection={setSelectedIndex}
            />

            {isPredicting && (
              <div className="absolute inset-0 rounded-2xl bg-slate-950/65 backdrop-blur-xs flex flex-col items-center justify-center gap-2">
                <Loader2 className="w-7 h-7 text-sky-400 animate-spin" />
                <span className="text-xs font-medium text-sky-200">AI 프레임 추론 실행 중...</span>
              </div>
            )}

            {prediction && !isPredicting && (
              <div className="absolute top-3 left-3 flex flex-wrap items-center gap-1.5 pointer-events-none">
                <span className="px-2 py-1 rounded-md text-[11px] font-mono bg-slate-950/80 backdrop-blur border border-slate-700/80 text-slate-200">
                  {prediction.original_filename}
                </span>
                <span className="px-2 py-1 rounded-md text-[11px] font-mono tabular-nums bg-slate-950/80 backdrop-blur border border-emerald-500/40 text-emerald-300">
                  {filteredDetections.length} / {detections.length} 명
                </span>
                {prediction.inference_ms > 0 && (
                  <span className="px-2 py-1 rounded-md text-[11px] font-mono tabular-nums bg-slate-950/80 backdrop-blur border border-sky-500/40 text-sky-300">
                    {prediction.inference_ms.toFixed(0)} ms · {prediction.backend_mode.toUpperCase()}
                  </span>
                )}
              </div>
            )}
          </div>

          {(errorMessage || statusMessage) && (
            <div
              className={`rounded-xl px-3.5 py-2.5 text-xs border flex items-center gap-2 ${
                errorMessage
                  ? 'bg-rose-500/10 border-rose-500/40 text-rose-200'
                  : 'bg-[#0B1221] border-slate-800 text-slate-300'
              }`}
            >
              {errorMessage ? <ShieldAlert className="w-4 h-4 text-rose-400 shrink-0" /> : <Sparkles className="w-4 h-4 text-sky-400 shrink-0" />}
              <span>{errorMessage ?? statusMessage}</span>
            </div>
          )}

          {/* Visual Sample Thumbnail Strip */}
          <div className="rounded-xl bg-[#0B1221] border border-slate-800/90 p-3.5 space-y-2.5">
            <div className="flex items-center justify-between">
              <span className="text-xs font-semibold text-slate-200">KBO 중계 샘플 갤러리</span>
              <span className="text-[11px] text-slate-500">{samples.length}개 프레임</span>
            </div>
            <div className="flex gap-2.5 overflow-x-auto pb-1.5">
              {samples.map((sample) => {
                const isActive = activeSampleName === sample.name;
                return (
                  <button
                    key={sample.name}
                    type="button"
                    onClick={() => void handleSampleClick(sample.name, sample.url)}
                    className={`group shrink-0 w-28 rounded-lg overflow-hidden border text-left transition cursor-pointer ${
                      isActive
                        ? 'border-sky-400 ring-2 ring-sky-400/30'
                        : 'border-slate-800 hover:border-slate-600'
                    }`}
                  >
                    <div className="aspect-video bg-slate-900 overflow-hidden">
                      <img
                        src={sample.url}
                        alt={sample.name}
                        loading="lazy"
                        className="w-full h-full object-cover group-hover:scale-105 transition duration-200"
                      />
                    </div>
                    <div className="px-2 py-1 text-[10px] font-mono text-slate-300 bg-slate-950/90 truncate">
                      {sample.name}
                    </div>
                  </button>
                );
              })}
              {samples.length === 0 && (
                <div className="text-xs text-slate-500 py-4">샘플 프레임이 없습니다. 이미지를 업로드해 분석하세요.</div>
              )}
            </div>
          </div>
        </div>

        {/* Right: Tactical Controls & Radar */}
        <div className="space-y-4 min-w-0">
          {/* Radar */}
          <FieldFormationRadar
            detections={detections}
            confThreshold={confThreshold}
            enabledClasses={enabledClasses}
            selectedIndex={selectedIndex}
            onSelectDetection={setSelectedIndex}
          />

          {/* Live HUD Controls */}
          <div className="rounded-xl bg-[#0B1221] border border-slate-800/90 p-3.5 space-y-3.5">
            <div className="flex items-center gap-2 text-xs font-semibold text-slate-200">
              <SlidersHorizontal className="w-3.5 h-3.5 text-sky-400" />
              <span>실시간 필터 (재추론 없음)</span>
            </div>

            <div className="space-y-1.5">
              <div className="flex justify-between text-[11px]">
                <span className="text-slate-400">신뢰도 임계치 (Confidence)</span>
                <span className="font-mono tabular-nums font-semibold text-sky-300">
                  {Math.round(confThreshold * 100)}%
                </span>
              </div>
              <input
                type="range"
                min={5}
                max={95}
                step={1}
                value={Math.round(confThreshold * 100)}
                onChange={(e) => setConfThreshold(Number(e.target.value) / 100)}
                className="w-full accent-sky-400 cursor-pointer"
              />
            </div>

            <div className="grid grid-cols-2 gap-1.5">
              {ROLES.map((role) => {
                const active = enabledClasses.has(role.key);
                const count = roleCounts[role.key] ?? 0;
                return (
                  <button
                    key={role.key}
                    type="button"
                    onClick={() => toggleClass(role.key)}
                    className={`flex items-center justify-between px-2.5 py-1.5 rounded-lg text-xs border transition cursor-pointer ${
                      active
                        ? role.badgeClass
                        : 'border-slate-800 bg-slate-900/60 text-slate-500 opacity-60'
                    }`}
                  >
                    <span className="flex items-center gap-1.5 font-medium">
                      <span
                        className="w-2 h-2 rounded-full shrink-0"
                        style={{ backgroundColor: active ? role.color : '#475569' }}
                      />
                      {role.labelKo}
                    </span>
                    <span className="font-mono tabular-nums text-[11px]">{count}</span>
                  </button>
                );
              })}
            </div>
          </div>

          {/* Pipeline Options */}
          <div className="rounded-xl bg-[#0B1221] border border-slate-800/90 p-3.5 space-y-2.5">
            <div className="flex items-center gap-2 text-xs font-semibold text-slate-200">
              <Layers className="w-3.5 h-3.5 text-emerald-400" />
              <span>분석 파이프라인 옵션</span>
            </div>
            <label className="flex items-center justify-between gap-2 text-xs text-slate-300 cursor-pointer">
              <span>방송 UI 영역 표시</span>
              <input
                type="checkbox"
                checked={showUiZones}
                onChange={(e) => setShowUiZones(e.target.checked)}
                className="accent-amber-400 w-4 h-4 cursor-pointer"
              />
            </label>
            <label className="flex items-center justify-between gap-2 text-xs text-slate-300 cursor-pointer">
              <span>UI 영역 마스킹 (재추론 반영)</span>
              <input
                type="checkbox"
                checked={applyUiMask}
                onChange={(e) => setApplyUiMask(e.target.checked)}
                className="accent-sky-400 w-4 h-4 cursor-pointer"
              />
            </label>
            <label className="flex items-center justify-between gap-2 text-xs text-slate-300 cursor-pointer">
              <span>유니폼 앵커 역할 보정</span>
              <input
                type="checkbox"
                checked={applyRoleRefiner}
                onChange={(e) => setApplyRoleRefiner(e.target.checked)}
                className="accent-emerald-400 w-4 h-4 cursor-pointer"
              />
            </label>
          </div>

          {/* Selected Object Inspector */}
          {selectedDet && (
            <div className="rounded-xl bg-slate-900/90 border border-sky-500/40 p-3.5 space-y-2 text-xs">
              <div className="flex items-center justify-between">
                <span className="font-semibold text-white flex items-center gap-2">
                  <span
                    className="w-2.5 h-2.5 rounded-full"
                    style={{ backgroundColor: roleColor(selectedDet.class_name) }}
                  />
                  {formatRoleKo(selectedDet.class_name)} ({selectedDet.class_name})
                </span>
                <span className="font-mono font-bold text-sky-300 tabular-nums">
                  {(selectedDet.confidence * 100).toFixed(1)}%
                </span>
              </div>
              <div className="grid grid-cols-2 gap-1.5 font-mono text-[11px] text-slate-400">
                <div>x1: {selectedDet.x1.toFixed(3)}</div>
                <div>y1: {selectedDet.y1.toFixed(3)}</div>
                <div>x2: {selectedDet.x2.toFixed(3)}</div>
                <div>y2: {selectedDet.y2.toFixed(3)}</div>
              </div>
              <div className="text-[11px] text-slate-400">
                UI 영역 중첩: {selectedDet.in_ui_zone ? '예 (방송 그래픽 내)' : '아니오 (그라운드)'}
              </div>
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
