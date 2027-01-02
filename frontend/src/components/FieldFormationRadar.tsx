import { formatRoleKo, roleColor } from '../lib/api';
import type { DetectionItem } from '../types/api';

interface FieldFormationRadarProps {
  detections: DetectionItem[];
  confThreshold: number;
  enabledClasses: Set<string>;
  selectedIndex: number | null;
  onSelectDetection: (index: number | null) => void;
}

export function FieldFormationRadar({
  detections,
  confThreshold,
  enabledClasses,
  selectedIndex,
  onSelectDetection,
}: FieldFormationRadarProps) {
  const visible = detections
    .map((det, idx) => ({ det, idx }))
    .filter(({ det }) => det.confidence >= confThreshold && enabledClasses.has(det.class_name));

  return (
    <div className="rounded-xl bg-[#0B1221] border border-slate-800/90 p-3.5 space-y-2.5">
      <div className="flex items-center justify-between">
        <span className="text-xs font-semibold text-slate-200">중계 프레임 배치 레이더</span>
        <span className="text-[11px] font-mono tabular-nums text-sky-400">{visible.length}명</span>
      </div>

      <svg viewBox="0 0 240 160" className="w-full h-auto rounded-lg bg-[#070B14] border border-slate-800/80">
        {/* Subtle broadcast frame grid */}
        <line x1="0" y1="53" x2="240" y2="53" stroke="#1E293B" strokeDasharray="3 3" strokeWidth="1" />
        <line x1="0" y1="106" x2="240" y2="106" stroke="#1E293B" strokeDasharray="3 3" strokeWidth="1" />
        <line x1="80" y1="0" x2="80" y2="160" stroke="#1E293B" strokeDasharray="3 3" strokeWidth="1" />
        <line x1="160" y1="0" x2="160" y2="160" stroke="#1E293B" strokeDasharray="3 3" strokeWidth="1" />

        {/* Subtle diamond motif */}
        <polygon
          points="120,28 195,95 120,148 45,95"
          fill="rgba(16, 185, 129, 0.05)"
          stroke="rgba(16, 185, 129, 0.25)"
          strokeWidth="1"
        />
        <circle cx="120" cy="95" r="9" fill="rgba(245, 158, 11, 0.08)" stroke="rgba(245, 158, 11, 0.3)" strokeWidth="1" />

        {visible.map(({ det, idx }) => {
          const cx = ((det.x1 + det.x2) / 2) * 240;
          const cy = ((det.y1 + det.y2) / 2) * 160;
          const color = roleColor(det.class_name);
          const isSelected = selectedIndex === idx;
          return (
            <g
              key={`${det.class_name}-${idx}`}
              role="button"
              tabIndex={0}
              aria-label={`${formatRoleKo(det.class_name)} ${(det.confidence * 100).toFixed(0)}% 선택`}
              onClick={() => onSelectDetection(idx)}
              onKeyDown={(e) => {
                if (e.key === 'Enter' || e.key === ' ') {
                  e.preventDefault();
                  onSelectDetection(idx);
                }
              }}
              className="cursor-pointer focus:outline-none"
            >
              {isSelected && <circle cx={cx} cy={cy} r="13" fill="none" stroke="#FFFFFF" strokeWidth="1.5" opacity="0.9" />}
              <circle cx={cx} cy={cy} r={isSelected ? 7.5 : 6} fill={color} stroke="#070B14" strokeWidth="1.5" />
              <text
                x={det.class_name === 'catcher' ? cx + 8 : cx}
                y={det.class_name === 'catcher' ? cy + 16 : cy - 10}
                textAnchor={det.class_name === 'catcher' ? 'start' : 'middle'}
                fill="#E2E8F0"
                fontSize="10"
                fontWeight="600"
              >
                {formatRoleKo(det.class_name)}
              </text>
            </g>
          );
        })}

        {visible.length === 0 && (
          <text x="120" y="84" textAnchor="middle" fill="#64748B" fontSize="11">
            표시 중인 객체 없음
          </text>
        )}
      </svg>
    </div>
  );
}
