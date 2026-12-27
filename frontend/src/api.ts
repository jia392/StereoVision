// A failed attempt keeps its processing stage and numeric evidence alongside the message.
export interface ScanDiagnostic {
  code: string;
  stage: string;
  message: string;
  metrics: Record<string, number | null>;
  attempt_id?: string;
  frame_id?: string;
}
// Readiness refers to a recent tracked stereo pair, not to the visual smoothness of depth.
export interface ScanTracking {
  state: string;
  can_capture: boolean;
  can_freeze?: boolean;
  message: string;
  image?: string | null;
  sequence?: number;
  metrics?: Record<string, number | null>;
}
// Carry structured diagnostics through the same error path as ordinary request failures.
export class ApiError extends Error {
  // Preserve the backend detail object for stage-specific UI feedback.
  constructor(
    message: string,
    public detail?: ScanDiagnostic,
  ) {
    super(message);
  }
}

/** Send a JSON or multipart request and preserve structured scan diagnostics. */
export async function api(
  url: string,
  method = "GET",
  body?: unknown,
): Promise<any> {
  // Let the browser assign multipart boundaries; ordinary objects use JSON content type.
  const form = body instanceof FormData;
  const r = await fetch("/api" + url, {
    method,
    headers: body && !form ? { "Content-Type": "application/json" } : undefined,
    body: body ? (form ? body : JSON.stringify(body)) : undefined,
  });
  if (!r.ok) {
    let message = r.statusText;
    let detail: ScanDiagnostic | undefined;
    try {
      const d = await r.json();
      if (d.detail && typeof d.detail === "object" && d.detail.code) {
        detail = d.detail;
      }
      message =
        typeof d.detail === "string" ? d.detail : JSON.stringify(d.detail);
    } catch {}
    throw new ApiError(detail?.message || message, detail);
  }
  return r.json();
}
// Frame packets contain preview URLs and metadata, not the full metric NumPy arrays.
export interface Frame {
  id: string;
  source: string;
  width: number;
  height: number;
  metric: boolean;
  processing_ms: number;
  processing_fps: number | null;
  capture_fps: number | null;
  skew_ms: number | null;
  valid_ratio: number;
  depth_range: number[];
  images: Record<string, string>;
  quality?: {
    scan_reference?: Record<string, number | null>;
    measurement_valid_ratio?: number;
    estimated_ratio?: number;
  };
}
// Preview points are sampled for transport; count describes the complete stored cloud.
export interface Cloud {
  frame_id?: string;
  source_camera?: {
    width: number;
    height: number;
    fx: number;
    fy: number;
    cx: number;
    cy: number;
  };
  source_quality?: {
    dense_ratio: number;
    supported_ratio: number;
    estimated_ratio: number;
    source_points: number;
    supported_points: number;
    estimated_points: number;
  };
  id?: string;
  count: number;
  displayed: number;
  points: number[][];
  colors: number[][];
  before?: number;
  original_count?: number;
}
