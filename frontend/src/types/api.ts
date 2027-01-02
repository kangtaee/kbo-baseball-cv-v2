export interface HealthResponse {
  status: string;
  version: string;
  v1_backend: string;
  v1_mode: string;
  v2_backend: string;
  v2_mode: string;
}

export interface SampleItem {
  name: string;
  url: string;
}

export interface DetectionItem {
  class_id: number;
  class_name: string;
  confidence: number;
  x1: number;
  y1: number;
  x2: number;
  y2: number;
  in_ui_zone: boolean;
}

export interface PredictResponse {
  id: string;
  original_filename: string;
  image_url: string;
  model_version: 'v1' | 'v2';
  backend_name: string;
  backend_mode: string;
  width: number;
  height: number;
  ui_mask_applied: boolean;
  role_refiner_applied: boolean;
  inference_ms: number;
  detections: DetectionItem[];
}

export interface SavedExperiment {
  id: string;
  original_filename: string;
  image_url: string;
  model_version: string;
  detection_count: number;
  detections: DetectionItem[];
  created_at: string;
}

export interface SaveExperimentPayload {
  id: string;
  original_filename: string;
  image_url: string;
  model_version: 'v1' | 'v2';
  detections: DetectionItem[];
}

export interface JobStatusResponse {
  job_id: string;
  original_filename: string;
  status: 'queued' | 'running' | 'completed' | 'failed';
  progress: number;
  message: string;
  video_url: string | null;
  summary: Array<Record<string, string | number>>;
  created_at: string;
  updated_at: string;
}

export interface PitchClipRelease {
  throwing_hand: 'right' | 'left';
  release_frame_index: number;
  release_time_sec: number;
  release_x: number;
  release_y: number;
  arm_slot_deg: number;
  peak_wrist_speed: number;
}

export interface PitchClipSegment {
  start_frame: number;
  end_frame: number;
  start_sec: number;
  end_sec: number;
  duration_sec: number;
}

export interface PitchClipSummary {
  label: string;
  matchup: string;
  segment: PitchClipSegment;
  valid_pose_frames: number;
  total_frames: number;
  release: PitchClipRelease;
}

export interface PitchDeltas {
  delta_release_x: number;
  delta_release_y: number;
  delta_arm_slot_deg: number;
  delta_peak_wrist_speed: number;
}

export interface PitchDemoMedia {
  comparison_png_url: string | null;
  clip_a_url: string | null;
  clip_b_url: string | null;
  ghost_overlay_url: string | null;
}

export interface PitchDemoResponse {
  source_title: string;
  source_channel: string;
  source_url: string;
  video_width: number;
  video_height: number;
  video_fps: number;
  video_duration_sec: number;
  total_frames: number;
  detector_model: string;
  pose_model: string;
  total_pitch_segments_found: number;
  background_mse: number;
  clip_a: PitchClipSummary;
  clip_b: PitchClipSummary;
  deltas_b_minus_a: PitchDeltas;
  media: PitchDemoMedia;
}

export interface AblationEntry {
  experiment: string;
  description: string;
  map50: number;
  mean_precision: number;
  mean_recall: number;
  cls_err: number;
  bg_fp: number;
  ui_bg_fp: number;
  missed_fn: number;
}

export interface BenchmarkEntry {
  model_name: string;
  runtime: string;
  precision: string;
  device: string;
  mean_ms: number;
  p50_ms: number;
  p95_ms: number;
  fps: number;
}

export interface DataHygieneSummary {
  total_images: number;
  train_images: number;
  val_images: number;
  test_images: number;
  atomic_groups: number;
  v1_leaked_frames: number;
  v1_leakage_pct: number;
  v2_leaked_frames: number;
  v2_leakage_pct: number;
  invalid_labels_removed: number;
  collisions_resolved: number;
}

export interface OpsBenchmarksResponse {
  dataset_hygiene: DataHygieneSummary;
  ablation: AblationEntry[];
  benchmarks: BenchmarkEntry[];
}
