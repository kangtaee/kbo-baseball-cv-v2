import { forwardRef, useEffect, useImperativeHandle, useRef, useState } from 'react';
import { DEFAULT_UI_ZONES, formatRoleKo, roleColor } from '../lib/api';
import type { DetectionItem } from '../types/api';

export interface BroadcastCanvasHandle {
  exportPng: (filename: string) => void;
}

interface BroadcastCanvasProps {
  imageUrl: string | null;
  detections: DetectionItem[];
  confThreshold: number;
  enabledClasses: Set<string>;
  showUiZones: boolean;
  selectedIndex: number | null;
  onSelectDetection: (index: number | null) => void;
}

function drawCornerBrackets(
  ctx: CanvasRenderingContext2D,
  x: number,
  y: number,
  w: number,
  h: number,
  len: number,
) {
  const l = Math.min(len, w * 0.3, h * 0.3);
  ctx.beginPath();
  // Top-left
  ctx.moveTo(x, y + l);
  ctx.lineTo(x, y);
  ctx.lineTo(x + l, y);
  // Top-right
  ctx.moveTo(x + w - l, y);
  ctx.lineTo(x + w, y);
  ctx.lineTo(x + w, y + l);
  // Bottom-right
  ctx.moveTo(x + w, y + h - l);
  ctx.lineTo(x + w, y + h);
  ctx.lineTo(x + w - l, y + h);
  // Bottom-left
  ctx.moveTo(x + l, y + h);
  ctx.lineTo(x, y + h);
  ctx.lineTo(x, y + h - l);
  ctx.stroke();
}

export const BroadcastCanvas = forwardRef<BroadcastCanvasHandle, BroadcastCanvasProps>(
  function BroadcastCanvas(
    { imageUrl, detections, confThreshold, enabledClasses, showUiZones, selectedIndex, onSelectDetection },
    ref,
  ) {
    const canvasRef = useRef<HTMLCanvasElement | null>(null);
    const imgRef = useRef<HTMLImageElement | null>(null);
    const [loadedUrl, setLoadedUrl] = useState<string | null>(null);
    const [loadError, setLoadError] = useState(false);

    useImperativeHandle(ref, () => ({
      exportPng(filename: string) {
        const canvas = canvasRef.current;
        if (!canvas || !canvas.width || !canvas.height || !imageUrl || loadedUrl !== imageUrl) {
          return;
        }
        const link = document.createElement('a');
        link.download = filename.replace(/\.[^.]+$/, '') + '_hud.png';
        link.href = canvas.toDataURL('image/png');
        link.click();
      },
    }));

    const redraw = () => {
      const canvas = canvasRef.current;
      const img = imgRef.current;
      if (!canvas) return;
      const ctx = canvas.getContext('2d');
      if (!ctx) return;

      if (!img || !imageUrl || loadedUrl !== imageUrl) {
        ctx.clearRect(0, 0, canvas.width, canvas.height);
        return;
      }
      const cw = img.naturalWidth || img.width;
      const ch = img.naturalHeight || img.height;
      if (!cw || !ch) return;

      canvas.width = cw;
      canvas.height = ch;

      ctx.clearRect(0, 0, cw, ch);
      ctx.drawImage(img, 0, 0, cw, ch);

      if (showUiZones) {
        ctx.save();
        ctx.fillStyle = 'rgba(245, 158, 11, 0.14)';
        ctx.strokeStyle = 'rgba(245, 158, 11, 0.72)';
        ctx.setLineDash([6, 4]);
        ctx.lineWidth = Math.max(1.5, cw / 540);
        const fontSize = Math.max(11, Math.round(cw / 70));
        ctx.font = `600 ${fontSize}px system-ui, sans-serif`;
        DEFAULT_UI_ZONES.forEach((zone) => {
          const zx = zone.x1 * cw;
          const zy = zone.y1 * ch;
          const zw = (zone.x2 - zone.x1) * cw;
          const zh = (zone.y2 - zone.y1) * ch;
          ctx.fillRect(zx, zy, zw, zh);
          ctx.strokeRect(zx, zy, zw, zh);
          ctx.fillStyle = '#FCD34D';
          ctx.fillText(`UI · ${zone.label}`, zx + 6, zy + fontSize + 4);
          ctx.fillStyle = 'rgba(245, 158, 11, 0.14)';
        });
        ctx.restore();
      }

      const strokeW = Math.max(2, Math.round(cw / 420));
      const fontSize = Math.max(12, Math.round(cw / 62));
      ctx.font = `700 ${fontSize}px "Pretendard", system-ui, sans-serif`;

      detections.forEach((det, idx) => {
        if (det.confidence < confThreshold || !enabledClasses.has(det.class_name)) return;
        const x = det.x1 * cw;
        const y = det.y1 * ch;
        const w = (det.x2 - det.x1) * cw;
        const h = (det.y2 - det.y1) * ch;
        const color = roleColor(det.class_name);
        const isSelected = selectedIndex === idx;

        ctx.save();
        // Subtle tint inside active detection
        ctx.fillStyle = isSelected ? `${color}36` : `${color}14`;
        ctx.fillRect(x, y, w, h);

        // Thin outer frame
        ctx.strokeStyle = isSelected ? '#FFFFFF' : `${color}88`;
        ctx.lineWidth = isSelected ? strokeW * 1.15 : Math.max(1, strokeW * 0.55);
        ctx.strokeRect(x, y, w, h);

        // Broadcast corner brackets
        ctx.strokeStyle = color;
        ctx.lineWidth = isSelected ? strokeW * 1.8 : strokeW * 1.25;
        drawCornerBrackets(ctx, x, y, w, h, Math.max(12, cw / 52));

        // Label pill
        const label = `${formatRoleKo(det.class_name)} ${Math.round(det.confidence * 100)}%`;
        const padX = 8;
        const pillH = fontSize + 10;
        const pillW = ctx.measureText(label).width + padX * 2;
        const pillY = y - pillH - 2 >= 0 ? y - pillH - 2 : y + 2;
        const pillX = Math.max(0, Math.min(cw - pillW, x));

        ctx.fillStyle = isSelected ? '#0F172A' : `${color}EE`;
        ctx.beginPath();
        ctx.roundRect(pillX, pillY, pillW, pillH, 5);
        ctx.fill();
        if (isSelected) {
          ctx.strokeStyle = color;
          ctx.lineWidth = 2;
          ctx.stroke();
        }

        ctx.fillStyle = isSelected ? '#F8FAFC' : '#06101C';
        ctx.textBaseline = 'middle';
        ctx.fillText(label, pillX + padX, pillY + pillH / 2 + 0.5);
        ctx.restore();
      });
    };

    useEffect(() => {
      imgRef.current = null;
      setLoadedUrl(null);
      setLoadError(false);
      if (canvasRef.current) {
        const ctx = canvasRef.current.getContext('2d');
        ctx?.clearRect(0, 0, canvasRef.current.width, canvasRef.current.height);
      }
      if (!imageUrl) return;
      let cancelled = false;
      const img = new Image();
      img.onload = () => {
        if (cancelled) return;
        imgRef.current = img;
        setLoadedUrl(imageUrl);
      };
      img.onerror = () => {
        if (cancelled) return;
        imgRef.current = null;
        setLoadedUrl(null);
        setLoadError(true);
      };
      img.src = imageUrl;
      return () => {
        cancelled = true;
      };
    }, [imageUrl]);

    useEffect(() => {
      redraw();
      // eslint-disable-next-line react-hooks/exhaustive-deps
    }, [loadedUrl, detections, confThreshold, enabledClasses, showUiZones, selectedIndex]);

    const handleCanvasClick = (event: React.MouseEvent<HTMLCanvasElement>) => {
      const canvas = canvasRef.current;
      if (!canvas) return;
      const rect = canvas.getBoundingClientRect();
      if (!rect.width || !rect.height) return;
      const nx = (event.clientX - rect.left) / rect.width;
      const ny = (event.clientY - rect.top) / rect.height;

      let hitIdx: number | null = null;
      let minArea = Infinity;
      detections.forEach((det, idx) => {
        if (det.confidence < confThreshold || !enabledClasses.has(det.class_name)) return;
        if (nx >= det.x1 && nx <= det.x2 && ny >= det.y1 && ny <= det.y2) {
          const area = (det.x2 - det.x1) * (det.y2 - det.y1);
          if (area < minArea) {
            minArea = area;
            hitIdx = idx;
          }
        }
      });
      onSelectDetection(hitIdx);
    };

    if (!imageUrl) {
      return (
        <div className="aspect-video w-full rounded-2xl bg-[#0B1221] studio-grid-bg border border-dashed border-slate-700/80 flex flex-col items-center justify-center text-slate-400 p-6 text-center">
          <div className="text-sm font-semibold text-slate-200">분석할 KBO 중계 장면을 선택하거나 업로드하세요</div>
          <div className="text-xs text-slate-500 mt-1">하단 샘플 썸네일 클릭 또는 PNG / JPG / WEBP 드래그 앤 드롭</div>
        </div>
      );
    }

    if (loadError) {
      return (
        <div className="aspect-video w-full rounded-2xl bg-[#0B1221] border border-rose-500/40 flex flex-col items-center justify-center text-rose-200 p-6 text-center">
          <div className="text-sm font-semibold">이미지를 불러오지 못했습니다</div>
          <div className="text-xs text-rose-300/80 mt-1">다른 프레임을 선택하거나 다시 업로드해 주세요.</div>
        </div>
      );
    }

    return (
      <div className="w-full rounded-2xl bg-[#04070D] border border-slate-800/90 overflow-hidden shadow-2xl shadow-black/40">
        <canvas
          ref={canvasRef}
          onClick={handleCanvasClick}
          className="w-full h-auto block cursor-crosshair"
        />
      </div>
    );
  },
);
