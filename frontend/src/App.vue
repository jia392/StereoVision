<script setup lang="ts">
import NumericInput from "./components/NumericInput.vue";
import {
  ref,
  reactive,
  computed,
  onMounted,
  onBeforeUnmount,
  watch,
} from "vue";
import { ElMessage, ElMessageBox } from "element-plus";
import {
  api,
  loadCloudDisplay,
  ApiError,
  type ScanDiagnostic,
  type Frame,
  type Cloud,
} from "./api";
import ImagePanel from "./components/ImagePanel.vue";
import CloudViewer from "./components/CloudViewer.vue";
// Workflow order is shared by navigation labels and page-specific state handling.
const pages = [
  "设备连接",
  "相机标定",
  "实时深度感知",
  "空间测量",
  "三维点云",
  "多视角重建",
  "数据管理",
];
// Reactive state separates the latest live packet from explicitly frozen measurement and scan frames.
const page = ref(0),
  collapsed = ref(false),
  busy = ref(false),
  frame = ref<Frame | null>(null),
  status = ref<any>({ camera: {}, settings: {} }),
  online = ref(false);
const pairs = ref<any[]>([]),
  pairId = ref(""),
  mode = ref("camera"),
  calib = ref<any>(null),
  samples = ref<any[]>([]),
  detectResult = ref<any>(null),
  rectify = ref<any>(null),
  files = ref<any[]>([]),
  scans = ref<any[]>([]);
const scanDiagnostic = ref<ScanDiagnostic | null>(null);
const scanPreview = ref<Frame | null>(null);
const scanPreviewActive = ref(false);
const scanSelectionId = ref("");
const previewFresh = ref(false);
let previewTimer: ReturnType<typeof setInterval> | undefined;
let previewVersion = 0;
let previewRequest = false;
let previewReceivedAt = 0;
const candidateStatusLabels: Record<string, string> = {
  draft: "待选框", pending: "待处理", processing: "处理中", accepted: "已采用", rejected: "未采用",
};
const scanIssueText: Record<string, string> = {
  scan_range_unavailable:
    "物体距离太近，当前分辨率无法覆盖所需视差。请后退，或增大任务的最近距离。",
  scan_range_low:
    "这张定格图的视差范围不足，请重新点击“定格画面”，程序会按任务距离重新计算。",
  scan_reference_range:
    "上一张已保存视角的视差范围不足，不能作为配准基准。请删除旧视角并重新定格拍摄，或创建新任务。",
  scan_reference_conflict: "多个参考视角给出的位置不一致，本次未保存。请增加重叠或回到已有视角附近重拍。",
  scan_reference_low:
    "当前帧可用于定位的可靠特征不足 15 个，尚不能作为扫描基准。请检查深度、改善纹理或调整拍摄距离。",
  scan_features_low:
    "图像本身可辨认的特征太少，请增加照明、避免模糊，并让物体或静止背景有清晰图案。",
  scan_matches_low:
    "两张图中能相互确认的特征不足 15 对，请增加重叠、避免模糊或重复图案。",
  scan_depth_low:
    "图像能匹配，但上一张的可靠深度不足 15 对，无法确定相机移动的实际尺度。请检查视差范围和深度质量。",
  scan_pnp_failed:
    "二维匹配与三维深度不能形成一致的相机位姿。请查看下方内点数与投影误差，检查模糊、深度及场景变化。",
  scan_geometry_low:
    "可靠点集中在过小区域，不能稳定判断运动。请让更多有纹理的静止区域进入画面。",
  scan_scene_low: "用于精细配准的可靠场景点不足 100 个，请先改善深度质量。",
  scan_icp_failed:
    "图像位姿已算出，但点云精细对齐未通过重叠、误差或修正量检查；本次没有加入任务。",
  scan_target_failed: "目标提取失败，请检查选框和距离范围。",
  scan_duplicate:
    "这组画面已经保存。请继续预览后重新定格，不要重复保存同一张。",
  scan_reference_missing: "上一张视角的原始帧文件缺失，请恢复文件或新建任务。",
  scan_input_failed: "扫描数据无法读取，请查看后端错误和保存的诊断记录。",
};
/** Translate known service errors into actionable Chinese messages. */
function friendlyError(message: string): string {
  // Translate known acquisition errors while retaining unknown diagnostic messages.
  if (message.includes("No camera frame available"))
    return "还没有摄像头画面，请先到设备连接页连接摄像头。";
  if (message.includes("Stop capture before probing"))
    return "请先断开摄像头，再查找可用设备。";
  if (message.includes("requires valid matching calibration"))
    return "请先完成相机标定，再进行实际距离测量。";
  if (message.includes("Calibration resolution does not match"))
    return "当前画面尺寸与标定不一致，请恢复标定时的分辨率，或重新标定。";
  if (message.includes("Frame expired"))
    return "这张定格画面已过期，请重新定格后再操作。";
  if (message.includes("Invalid depth at"))
    return "所选位置没有有效距离，请选择纹理清晰的位置，或重新定格后测量。";
  if (message.includes("Region contains no valid depth"))
    return "所选区域没有有效距离，请更换区域。";
  if (message.includes("Both cameras must detect"))
    return "左右画面都需要识别出完整棋盘格，请调整位置并保持静止。";
  if (message.includes("independent measurement support"))
    return "这个位置只有平滑估计，缺少可靠测量支持；请选择纹理清晰的位置。";
  if (message.includes("Scan calibration changed"))
    return "当前标定与任务创建时不同，请恢复原标定或创建新任务。";
  if (message.includes("exact image pair is already captured"))
    return "这组画面已经保存，请继续预览，移动相机后重新定格。";
  if (message.includes("Target region contains too few"))
    return "所选物体的有效深度点太少，请检查距离范围、照明和物体纹理，再重新选择。";
  if (message.includes("Saved scan frame is missing"))
    return "任务原始帧文件缺失，请从备份恢复，或创建新任务。";
  if (message.includes("Scanning requires valid"))
    return "请先完成或载入匹配当前分辨率的相机标定，再创建扫描任务。";
  if (message.includes("Scan far distance"))
    return "最远距离必须大于最近距离。";
  if (message.includes("Select a valid target rectangle"))
    return "请在画面内选取有面积的物体区域，点击两个不同的对角。";
  return message;
}
const pageGuides = [
  "插好外接双目摄像头，关闭其他相机软件，然后点击连接。",
  "填写棋盘格尺寸，拍摄不同姿态，再计算标定结果。",
  "查看实时画面与距离分布。黑色区域表示没有可用深度。",
  "先定格画面，再点击测距；两点测量始终使用同一张画面。",
  "从深度生成三维点云，旋转查看，按需精简并导出。",
  "物体保持不动，移动整台双目摄像头，逐次拍摄并合并视角。",
  "预览、下载和管理保存在本机的图像、标定与三维文件。",
];
const camera = reactive({
  input_mode: "sbs",
  swap: false,
  left: 1,
  right: 1,
  width: 1280,
  height: 480,
  fps: 15,
});
watch(page, (value) => {
  document.documentElement.classList.toggle(
    "workbench-locked",
    value === 2 || value === 4,
  );
  window.scrollTo({ top: 0 });
});
// Keep initial values and the reset action in one matching preset.
const defaultMatchSettings = {
  sgbm_p1: null as number | null,
  sgbm_p2: null as number | null,
  wls_preserve_verified: false,
  wls_enabled: true,
  wls_lambda: 80000,
  wls_sigma: 1.3,
  wls_confidence: 128,
  lr_max_diff: 1,
  algorithm: "SGBM",
  min_disparity: 0,
  num_disparities: 96,
  block_size: 9,
  uniqueness: 10,
  speckle_window: 50,
  speckle_range: 32,
};
const settings = reactive({
  ...defaultMatchSettings,
  min_depth: 0.1,
  max_depth: 5,
});
/** Restore matching defaults while preserving the selected metric depth limits. */
function resetMatchSettings() {
  Object.assign(settings, defaultMatchSettings);
  ElMessage.info("已恢复默认匹配参数，请点击“应用并计算”；已有点云需要重新生成。");
}
const board = reactive({ cols: 9, rows: 6, square_m: 0.0225 }),
  cloud = ref<Cloud | null>(null),
  cloudSize = ref(1.2),
  cloudDisplayMode = ref("full"),
  cloudDensity = ref(100),
  cloudMode = ref("rgb"),
  cloudFilter = reactive({
    voxel: 0.005,
    outliers: true,
    z_min: 0.1,
    z_max: 5,
    plane: false,
  });
// Density controls only the shuffled display buffer; stored/exported coordinates remain complete.
const cloudRenderLimit = computed(() => {
  const available = cloud.value?.displayed || 0;
  const cap = cloudDisplayMode.value === "preview" ? Math.min(120000, available) : available;
  return Math.round(cap * cloudDensity.value / 100);
});
const scanCloud = ref<Cloud | null>(null),
  scan = ref<any>(null),
  scanName = ref("物体扫描"),
  scanNear = ref(0.15),
  scanFar = ref(2),
  scanFrozen = ref<Frame | null>(null),
  scanCorners = ref<number[][]>([]);
// Convert the two selected image corners into normalized bounds accepted by the scan API.
const scanRegion = computed(() => {
  if (scanCorners.value.length !== 2) return null;
  const [a, b] = scanCorners.value;
  return [
    Math.min(a[0], b[0]),
    Math.min(a[1], b[1]),
    Math.max(a[0], b[0]),
    Math.max(a[1], b[1]),
  ];
});
/** Map two image clicks to a normalized target rectangle. */
function selectScanRegion(e: MouseEvent) {
  if (!scanFrozen.value || busy.value) return;
  // The image element has its native aspect ratio, so normalized clicks map directly to pixels.
  const bounds = (e.currentTarget as HTMLImageElement).getBoundingClientRect();
  if (scanCorners.value.length === 2) scanCorners.value = [];
  scanCorners.value.push([
    Math.max(0, Math.min(1, (e.clientX - bounds.left) / bounds.width)),
    Math.max(0, Math.min(1, (e.clientY - bounds.top) / bounds.height)),
  ]);
}
const measureMode = ref("point"),
  frozen = ref<Frame | null>(null),
  selected = ref<number[][]>([]),
  measurement = ref<any>(null),
  warning = ref(0.5),
  freezeLock = ref(false);
const measurementImage = ref<HTMLImageElement>(),
  preview = ref(""),
  fileSearch = ref(""),
  batchResult = ref<any[]>([]);
const modelPreview = ref(""),
  scanModel = ref(""),
  meshBuilding = ref(false),
  autoDetect = ref(true);
let detectionTimer: ReturnType<typeof setInterval> | undefined;
let ws: WebSocket | undefined,
  reconnect: ReturnType<typeof setTimeout> | undefined,
  alive = true;
/** Run a UI action with shared busy state and structured error reporting. */
async function task(fn: () => Promise<void>) {
  if (busy.value) return;
  busy.value = true;
  try {
    await fn();
  } catch (e) {
    if (e instanceof ApiError && e.detail) scanDiagnostic.value = e.detail;
    ElMessage.error({
      message:
        e instanceof ApiError && e.detail
          ? scanIssueText[e.detail.code] || e.detail.message
          : friendlyError((e as Error).message),
      duration: 8000,
      showClose: true,
    });
  } finally {
    busy.value = false;
  }
}
/** Subscribe to live frame packets over the backend WebSocket. */
function connect() {
  // The socket carries previews and telemetry; metric arrays stay on the server.
  ws = new WebSocket(
    `${location.protocol === "https:" ? "wss:" : "ws:"}//${location.host}/ws/stream`,
  );
  ws.onopen = () => (online.value = true);
  ws.onmessage = (e) => {
    const m = JSON.parse(e.data);
    if (m.type === "frame" && !freezeLock.value) frame.value = m.frame;
    if (m.type === "status") status.value = m.status;
  };
  ws.onclose = () => {
    online.value = false;
    if (alive) reconnect = setTimeout(connect, 2000);
  };
}
/** Synchronize camera, calibration, saved pairs, tasks, and files with the server. */
async function refresh() {
  const [p, c, s, f, ss] = await Promise.all([
    api("/pairs"),
    api("/calibration"),
    api("/calibration/samples"),
    api("/files"),
    api("/scans"),
  ]);
  pairs.value = p;
  calib.value = c;
  samples.value = s;
  files.value = f;
  scans.value = ss;
  if (!pairId.value && p.length) pairId.value = p[0].id;
}
// Start one live subscription and one chessboard detection timer for this application instance.
onMounted(async () => {
  connect();
  detectionTimer = setInterval(async () => {
    if (
      page.value === 1 &&
      mode.value === "camera" &&
      autoDetect.value &&
      !busy.value &&
      status.value.camera.running
    ) {
      try {
        detectResult.value = await api(
          "/calibration/detect",
          "POST",
          boardRequest(),
        );
      } catch {}
    }
  }, 1200);
  await task(async () => {
    const s = await api("/status");
    status.value = s;
    Object.assign(settings, s.settings);
    await refresh();
    if (s.frame_id) frame.value = await api("/frames/latest");
  });
});
// Release timers and the socket so leaving the page does not keep background callbacks alive.
onBeforeUnmount(() => {
  void stopScanPreview().catch(() => {});
  document.documentElement.classList.remove("workbench-locked");
  alive = false;
  clearTimeout(reconnect);
  clearInterval(detectionTimer);
  ws?.close();
});
/** Read selected browser files from an upload input. */
function fileList(e: Event) {
  return Array.from((e.target as HTMLInputElement).files || []).sort((a, b) =>
    a.name.localeCompare(b.name, undefined, { numeric: true }),
  );
}
const leftUploads = ref<File[]>([]),
  rightUploads = ref<File[]>([]);
/** Upload the selected stereo images and refresh the offline pair list. */
async function upload() {
  await task(async () => {
    if (
      !leftUploads.value.length ||
      leftUploads.value.length !== rightUploads.value.length
    )
      throw new Error("请分别选择数量相等的左右图像；按文件名自然排序配对");
    const d = new FormData();
    leftUploads.value.forEach((f) => d.append("left", f));
    rightUploads.value.forEach((f) => d.append("right", f));
    const r = await api("/pairs", "POST", d);
    await refresh();
    pairId.value = r[0].id;
    ElMessage.success(`已导入 ${r.length} 对真实图像`);
  });
}
/** Compute depth for the currently selected offline stereo pair. */
async function processPair() {
  await task(async () => {
    if (!pairId.value) throw new Error("请先导入并选择图像对");
    freezeLock.value = false;
    frozen.value = null;
    await api("/settings", "PUT", settings);
    frame.value = await api(`/pairs/${pairId.value}/process`, "POST");
    ElMessage.success("处理完成");
  });
}
/** Send a capture control action and refresh camera state. */
async function cameraAction(action: string) {
  await task(async () => {
    if (action === "start") {
      freezeLock.value = false;
      await api("/settings", "PUT", settings);
      await api("/camera/start", "POST", camera);
    } else {
      if (action === "live" || action === "resume") freezeLock.value = false;
      await api(`/camera/${action}`, "POST");
    }
  });
}
/** Save matching parameters and recompute an active offline pair. */
async function applySettings() {
  await task(async () => {
    await api("/settings", "PUT", settings);
    if (frame.value?.source === "offline" && pairId.value) {
      freezeLock.value = false;
      frame.value = await api(`/pairs/${pairId.value}/process`, "POST");
    }
    ElMessage.success("参数已应用");
  });
}
/** Parse and upload a selected calibration JSON file. */
async function importCalibration(e: Event) {
  const f = (e.target as HTMLInputElement).files?.[0];
  if (!f) return;
  await task(async () => {
    calib.value = await api(
      "/calibration/import",
      "POST",
      JSON.parse(await f.text()),
    );
    await refresh();
    ElMessage.success("已导入标定参数，请重新处理图像");
  });
}
// Offline calibration needs a pair identifier; camera calibration uses the current capture.
const boardRequest = () => ({
  ...board,
  ...(mode.value === "offline" ? { pair_id: pairId.value } : {}),
});
/** Check both current images for the configured calibration chessboard. */
async function detect() {
  await task(async () => {
    detectResult.value = await api(
      "/calibration/detect",
      "POST",
      boardRequest(),
    );
  });
}
/** Save one paired chessboard observation and refresh the sample list. */
async function collect() {
  await task(async () => {
    await api("/calibration/samples", "POST", boardRequest());
    await refresh();
  });
}
/** Compute calibration using the collected chessboard samples. */
async function solve() {
  await task(async () => {
    calib.value = await api("/calibration/solve", "POST", board);
    await refresh();
    ElMessage.success(
      "标定完成。请查看下方结果，并用水平辅助线检查左右画面是否对齐。",
    );
  });
}
/** Stop live processing and retain the latest frame for measurement. */
async function freeze() {
  await task(async () => {
    freezeLock.value = true;
    await api("/camera/freeze", "POST");
    frozen.value = await api("/frames/latest");
    frame.value = frozen.value;
    selected.value = [];
    measurement.value = null;
  });
}
/** Convert image clicks into point or region measurement requests. */
async function clickMeasure(e: MouseEvent) {
  if (!frozen.value || !measurementImage.value) return;
  // Convert CSS display coordinates back to native image pixels before requesting XYZ.
  const r = measurementImage.value.getBoundingClientRect();
  const x = Math.min(
      frozen.value.width - 1,
      Math.floor(((e.clientX - r.left) / r.width) * frozen.value.width),
    ),
    y = Math.min(
      frozen.value.height - 1,
      Math.floor(((e.clientY - r.top) / r.height) * frozen.value.height),
    );
  const n = measureMode.value === "point" ? 1 : 2;
  if (selected.value.length >= n) selected.value = [];
  selected.value.push([x, y]);
  if (selected.value.length < n) return;
  await task(async () => {
    // Point distance and rectangle statistics share one frozen source frame.
    let body: any = { points: selected.value, warning_m: warning.value };
    if (measureMode.value === "region") {
      const [a, b] = selected.value;
      body = {
        points: [],
        region: [
          Math.min(a[0], b[0]),
          Math.min(a[1], b[1]),
          Math.max(a[0], b[0]) + 1,
          Math.max(a[1], b[1]) + 1,
        ],
        warning_m: warning.value,
      };
    }
    measurement.value = await api(
      `/frames/${frozen.value!.id}/measure`,
      "POST",
      body,
    );
  });
}
const cloudSource = ref<Frame | null>(null);
const savedCloudImage = ref("");
/** Reopen saved points for display comparisons without processing or writing any geometry. */
async function loadLatestCloud() {
  await task(async () => {
    const metadata = await api("/clouds/latest");
    cloud.value = await loadCloudDisplay(metadata);
    cloudSource.value = null;
    savedCloudImage.value = `/api/files/frames/${metadata.frame_id}/left.png`;
  });
}
/** Resume camera preview before capturing a replacement point cloud. */
async function resumeCloudPreview() {
  await task(async () => {
    if (!status.value.camera.running)
      throw new Error("请先在设备连接页连接摄像头，再返回这里预览。");
    await api("/camera/resume", "POST");
    await api("/camera/live", "POST");
    freezeLock.value = false;
    savedCloudImage.value = "";
    status.value = await api("/status");
  });
}
/** Capture or process the latest stereo pair and request its colored cloud. */
async function makeCloud() {
  await task(async () => {
    if (mode.value === "camera") {
      const state = await api("/status");
      if (!state.camera.running)
        throw new Error("摄像头尚未连接，请先连接设备。");
      const previousId = state.frame_id;
      await api("/camera/resume", "POST");
      await api("/camera/live", "POST");
      freezeLock.value = false;
      // Wait for a newly processed camera frame rather than reusing the old frozen result.
      const deadline = Date.now() + 12000;
      let fresh = false;
      while (Date.now() < deadline) {
        const current = await api("/status");
        if (current.camera.error || current.error)
          throw new Error(friendlyError(current.camera.error || current.error));
        if (current.frame_id && current.frame_id !== previousId) {
          fresh = true;
          break;
        }
        await new Promise((resolve) => setTimeout(resolve, 150));
      }
      if (!fresh)
        throw new Error(
          "未等到新的深度画面，请检查设备连接和标定分辨率后重试。",
        );
    }
    await api("/camera/freeze", "POST");
    freezeLock.value = true;
    frame.value = await api("/frames/latest");
    if (!frame.value?.metric)
      throw new Error("请先完成当前分辨率的相机标定，才能生成三维点云。");
    const source = frame.value;
    const result = await api(`/frames/${source.id}/cloud?include_preview=false`, "POST");
    cloud.value = await loadCloudDisplay(result);
    // Keep the preview image tied to the exact frame that produced the displayed cloud.
    cloudSource.value = source;
    savedCloudImage.value = "";
    status.value = await api("/status");
    await refresh();
  });
}
/** Apply the selected filters to the stored cloud and refresh its preview. */
async function filterCloud() {
  await task(async () => {
    cloud.value = await loadCloudDisplay(await api(
      `/clouds/${cloud.value!.id}/filter?include_preview=false`,
      "POST",
      cloudFilter,
    ));
  });
}
/** Restore saved geometry, then load its complete display buffer without recapturing an image. */
async function restoreCloud() {
  await task(async () => {
    cloud.value = await loadCloudDisplay(await api(`/clouds/${cloud.value!.id}/restore?include_preview=false`, "POST"));
  });
}
/** Create a reconstruction task with the selected metric depth limits. */
async function createScan() {
  await task(async () => {
    await stopScanPreview();
    scanDiagnostic.value = null;
    scan.value = await api("/scans", "POST", {
      name: scanName.value,
      near: scanNear.value,
      far: scanFar.value,
    });
    scanCloud.value = null;
    scanModel.value = "";
    scanFrozen.value = null;
    scanCorners.value = [];
    await refresh();
    ElMessage.success("任务已创建。开启预览后可连续保存候选图片，拍完再统一处理。");
  });
}
/** Stop local preview requests without stopping the shared physical camera. */
function endPreviewPoll() {
  previewVersion++;
  clearInterval(previewTimer);
  previewTimer = undefined;
  previewFresh.value = false;
  scanPreviewActive.value = false;
}
/** Release obsolete tracker resources while keeping ordinary capture available. */
async function stopScanPreview() {
  const id = scan.value?.id;
  endPreviewPoll();
  if (id) await api(`/scans/${id}/tracking/stop`, "POST");
}
/** Read a plain image preview; no pose or depth quality gate is used while collecting. */
async function pollScanPreview(id: string, version: number) {
  previewFresh.value = Date.now() - previewReceivedAt < 2000;
  if (previewRequest) return;
  previewRequest = true;
  try {
    const result: Frame = await api(`/scans/${id}/preview`);
    if (version !== previewVersion || scan.value?.id !== id || page.value !== 5) return;
    scanPreview.value = result;
    previewReceivedAt = Date.now();
    previewFresh.value = true;
  } catch {
    if (version === previewVersion) previewFresh.value = false;
  } finally {
    previewRequest = false;
  }
}
/** Resume collection after creation or optional object-rectangle editing. */
async function beginScanPreview() {
  await stopScanPreview();
  await api(`/scans/${scan.value.id}/preview/start`, "POST");
  scanFrozen.value = null;
  scanCorners.value = [];
  scanSelectionId.value = "";
  freezeLock.value = false;
  scanPreviewActive.value = true;
  const id = scan.value.id, version = previewVersion;
  previewReceivedAt = Date.now();
  previewTimer = setInterval(() => pollScanPreview(id, version), 350);
  await pollScanPreview(id, version);
}
/** Open image-only preview, without starting continuous localization. */
async function resumeScan() {
  await task(beginScanPreview);
}
/** Save one original stereo pair immediately; registration is deferred to the batch job. */
async function freezeScan() {
  await task(async () => {
    if (!previewFresh.value) throw new Error("请先开启预览，等画面更新后再拍摄。");
    const result = await api(`/scans/${scan.value.id}/candidates/capture`, "POST");
    scan.value = result.scan;
    scanCloud.value = null;
    scanModel.value = "";
    ElMessage.success(`已保存 ${scan.value.candidates.length} 张候选，可继续移动后拍摄。`);
  });
}
/** Open an already saved candidate for optional object selection. */
async function editScanCandidate(id: string) {
  await task(async () => {
    await stopScanPreview();
    const result = await api(`/scans/${scan.value.id}/candidates/${id}`);
    scanFrozen.value = result.frame;
    scanSelectionId.value = id;
    const region = result.candidate.region;
    scanCorners.value = region ? [[region[0], region[1]], [region[2], region[3]]] : [];
    freezeLock.value = true;
  });
}
/** Save only the selection; weak-depth images remain available for later batch processing. */
async function captureView() {
  await task(async () => {
    if (!scanSelectionId.value || !scanRegion.value) throw new Error("请点击物体区域的两个对角。");
    scan.value = await api(`/scans/${scan.value.id}/candidates/${scanSelectionId.value}`, "PUT", { region: scanRegion.value });
    scanCloud.value = null;
    scanModel.value = "";
    await beginScanPreview();
    ElMessage.success("选框已保存，可继续采集。");
  });
}
/** Build thumbnail URLs for both new captures and legacy saved frames. */
function candidateThumb(candidate: any) {
  return candidate.source_frame_id
    ? `/api/files/frames/${candidate.source_frame_id}/left.png`
    : `/api/files/scans/${scan.value.id}/candidates/${candidate.id}/left.png`;
}
/** Remove a candidate from the job while keeping its original files on disk. */
async function removeScanCandidate(id: string) {
  await task(async () => {
    scan.value = await api(`/scans/${scan.value.id}/candidates/${id}`, "DELETE");
    scanCloud.value = null;
    scanModel.value = "";
    if (scanSelectionId.value === id) await beginScanPreview();
  });
}
/** Recover a long-running batch after a request disconnect or browser reload. */
async function monitorScanBatch(id: string) {
  while (scan.value?.id === id && scan.value.batch?.state === "running") {
    await new Promise(resolve => setTimeout(resolve, 700));
    if (page.value !== 5 || scan.value?.id !== id) return;
    scan.value = await api(`/scans/${id}/collection`);
  }
  if (scan.value?.id !== id) return;
  if (scan.value.batch?.state !== "complete")
    throw new Error(scan.value.batch?.message || "处理已停止，原图已保留。");
  if (scan.value.fused) scanCloud.value = await api(`/scans/${id}/cloud`);
  else if (scan.value.views.length) scanCloud.value = await api(`/scans/${id}/cloud?view_id=${scan.value.views[0].id}`);
}
/** Poll progress while the server checks candidates and connects valid views. */
async function fuse() {
  await task(async () => {
    if (scanSelectionId.value) {
      if (!scanRegion.value) throw new Error("请先完成物体选框的两个对角，或继续预览后再处理。");
      scan.value = await api(`/scans/${scan.value.id}/candidates/${scanSelectionId.value}`, "PUT", { region: scanRegion.value });
    }
    await stopScanPreview();
    scanCloud.value = null;
    scanModel.value = "";
    const id = scan.value.id;
    let polling = false, finished = false;
    const timer = setInterval(async () => {
      if (polling) return;
      polling = true;
      try {
        const state = await api(`/scans/${id}/collection`);
        if (!finished && scan.value?.id === id) scan.value = state;
      } catch {} finally { polling = false; }
    }, 700);
    try {
      const result = await api(`/scans/${id}/batch`, "POST");
      finished = true;
      scan.value = result.scan;
      scanCloud.value = result.cloud;
      scanModel.value = "";
      await refresh();
      ElMessage.info(result.scan.batch.message);
    } catch (error) {
      // Always refresh the terminal state instead of leaving the last running percentage on screen.
      let state;
      try { state = await api(`/scans/${id}/collection`); } catch { throw error; }
      finished = true;
      clearInterval(timer);
      scan.value = state;
      if (state.batch?.state === "running") {
        ElMessage.warning("请求连接中断，后台仍在处理；正在恢复进度，请勿重复点击。");
        await monitorScanBatch(id);
      } else if (state.batch?.state === "complete") {
        await monitorScanBatch(id);
      } else {
        throw new Error(state.batch?.message || (error as Error).message);
      }
    } finally {
      finished = true;
      clearInterval(timer);
    }
  });
}
/** Restore a saved task and its available reconstruction result. */
async function restoreScan(id: string) {
  await task(async () => {
    await stopScanPreview();
    scan.value = await api(`/scans/${id}/collection`);
    scanDiagnostic.value = scan.value.last_attempt || null;
    scanFrozen.value = null;
    scanCorners.value = [];
    scanModel.value = "";
    scanCloud.value = null;
    const s = scan.value;
    if (s.batch?.state === "running") { await monitorScanBatch(id); return; }
    if (s.fused) scanCloud.value = await api("/scans/" + id + "/cloud");
    else if (s.views.length && (!s.batch || s.batch.state === "complete"))
      scanCloud.value = await api(
        "/scans/" + id + "/cloud?view_id=" + s.views[0].id,
      );
    if (s.fused && s.texture_model?.preview) scanModel.value = s.texture_model.preview;
  });
}
// Search filters only the displayed list; it does not modify stored project files.
const visibleFiles = computed(() =>
  files.value.filter((f) =>
    f.path.toLowerCase().includes(fileSearch.value.toLowerCase()),
  ),
);
/** Confirm deletion and refresh the stored project file list. */
async function deleteFile(name: string) {
  await task(async () => {
    await ElMessageBox.confirm(`删除 ${name}？此操作不可恢复。`, "删除文件", {
      type: "warning",
    });
    await api("/files/" + name, "DELETE");
    await refresh();
  });
}
/** Load selected file metadata or a supported geometric preview. */
async function inspectFile(name: string) {
  await task(async () => {
    if (name.endsWith(".json"))
      preview.value = JSON.stringify(await api("/files/" + name), null, 2);
    else if (/\.(png|jpg|jpeg)$/i.test(name))
      preview.value = "/api/files/" + name;
    else if (name.endsWith(".ply")) modelPreview.value = "/api/files/" + name;
    else ElMessage.info("请下载后使用 NumPy 或文本编辑器打开");
  });
}
/** Switch workflow pages and clear transient interaction state. */
function changePage(i: number) {
  if (page.value === 5 && i !== 5) { void stopScanPreview().catch(() => {}); freezeLock.value = false; }
  page.value = i;
  if (i === 6) task(refresh);
}
</script>

<template>
  <aside :class="['sidebar', { collapsed }]">
    <div class="brand">
      <b>◫</b
      ><span v-if="!collapsed"
        >BINOCULAR<span class="brand-sub">STEREO WORKBENCH</span></span
      >
    </div>
    <button class="collapse" @click="collapsed = !collapsed">
      {{ collapsed ? "展开导航 →" : "← 收起导航" }}
    </button>
    <nav>
      <button
        v-for="(p, i) in pages"
        :key="p"
        :title="p"
        :class="{ active: page === i }"
        @click="changePage(i)"
      >
        <span class="nav-num">{{ String(i + 1).padStart(2, "0") }}</span><span
          v-if="!collapsed"
          >{{ p }}</span
        >
      </button>
    </nav>
  </aside>
  <main
    :class="{ wide: collapsed, 'fixed-workbench': page === 2 || page === 4 }"
    v-loading="busy"
    element-loading-text="正在处理真实数据，请稍候…"
  >
    <header>
      <div>
        <span class="eyebrow"
          >BINOCULAR STEREO / {{ String(page + 1).padStart(2, "0") }}</span
        >
        <h1>{{ pages[page] }}</h1>
        <p class="page-intro">{{ pageGuides[page] }}</p>
      </div>
    </header>
    <el-alert
      v-if="status.error || status.camera?.error"
      :title="friendlyError(status.error || status.camera.error)"
      type="error"
      :closable="false"
      show-icon
    />
    <el-alert
      v-if="!calib"
      title="请先在“相机标定”中完成标定或导入文件，之后才能显示实际距离、进行测量和生成点云。"
      type="warning"
      :closable="false"
      show-icon
    />

    <template v-if="page === 0">
      <div class="toolbar">
        <el-radio-group v-model="mode"
          ><el-radio-button value="offline">离线双目图像</el-radio-button
          ><el-radio-button value="camera"
            >实时摄像头</el-radio-button
          ></el-radio-group
        ><span class="muted">连接摄像头实时查看，或导入之前拍摄的左右图像</span>
      </div>
      <section class="panel" v-if="mode === 'offline'">
        <div class="panel-heading"><h2>导入图像对</h2></div>
        <p class="muted">
          左右列表分别按文件名自然排序，一一配对。请确认左右顺序、图像尺寸与标定分辨率。
        </p>
        <div class="input-grid">
          <label
            >左侧图像（可多选）<input
              type="file"
              accept="image/*"
              multiple
              @change="leftUploads = fileList($event)" /></label
          ><label
            >右侧图像（可多选）<input
              type="file"
              accept="image/*"
              multiple
              @change="rightUploads = fileList($event)"
          /></label>
        </div>
        <div class="toolbar">
          <el-button type="primary" @click="upload"
            >导入 {{ leftUploads.length }} /
            {{ rightUploads.length }} 张</el-button
          ><el-select
            v-model="pairId"
            placeholder="选择已导入图像对"
            class="pair-select"
            ><el-option
              v-for="p in pairs"
              :key="p.id"
              :label="p.name"
              :value="p.id" /></el-select
          ><el-button :disabled="!pairId" @click="processPair"
            >处理当前图像对</el-button
          ><el-button
            :disabled="!pairs.length"
            @click="
              task(async () => {
                batchResult = await api('/pairs/batch/process', 'POST', {
                  ids: pairs.map((p) => p.id),
                });
                await refresh();
              })
            "
            >依次处理并保存全部</el-button
          >
        </div>
        <el-table v-if="batchResult.length" :data="batchResult"
          ><el-table-column prop="pair_id" label="图像对" /><el-table-column
            prop="ok"
            label="是否成功" /><el-table-column
            prop="error"
            label="失败原因" /><el-table-column prop="folder" label="保存目录"
        /></el-table>
      </section>
      <section class="panel camera-preset">
        <h2>连接我们的双目摄像头</h2>
        <p class="muted">
          已按当前使用的外接双目摄像头设置好参数，不需要查找设备或调整输入方式。
        </p>
        <div class="camera-preset-specs">
          <div>
            <span>使用设备</span><strong>外接双目摄像头 · 编号 1</strong>
          </div>
          <div>
            <span>采集画面</span><strong>左右并排 · 总尺寸 1280 × 480</strong>
          </div>
          <div>
            <span>左右各自画面</span><strong>640 × 480 · 目标 15 帧/秒</strong>
          </div>
        </div>
        <ol class="connection-steps">
          <li>插好摄像头 USB，关闭 Windows“相机”和其他占用摄像头的软件。</li>
          <li>点击下方“连接摄像头”，等待左右画面出现。</li>
          <li>
            初次使用先遮挡两个镜头检查左右是否对应，再进入“相机标定”；已有标定且设备未改变，可直接查看深度或生成点云。
          </li>
        </ol>
        <div class="toolbar">
          <el-button
            type="primary"
            :disabled="status.camera.running"
            @click="cameraAction('start')"
            >连接摄像头</el-button
          ><el-button
            :disabled="!status.camera.running"
            @click="cameraAction(status.camera.paused ? 'resume' : 'pause')"
            >{{ status.camera.paused ? "继续采集" : "暂停采集" }}</el-button
          ><el-button
            type="danger"
            plain
            :disabled="!status.camera.running"
            @click="cameraAction('stop')"
            >断开摄像头</el-button
          >
        </div>
        <p class="camera-connection-state">
          {{
            status.camera.error
              ? "读取出现问题，请查看上方提示。"
              : status.camera.running
                ? status.camera.paused
                  ? "已连接，采集已暂停。"
                  : status.live
                    ? "已连接，正在采集。"
                    : "已连接，处理画面已定格。可在深度或点云页恢复预览。"
                : "尚未连接，请插好设备后点击“连接摄像头”。"
          }}
        </p>
        <p v-if="status.camera.frame_size" class="muted">
          设备实际输出 {{ status.camera.frame_size.join(" × ") }}，拆分后每目
          {{ status.camera.frame_size[0] / 2 }} ×
          {{ status.camera.frame_size[1] }}。请与原标定的 640 × 480 核对。
        </p>
        <p class="muted">
          当前默认使用设备
          1，不会自动切换到电脑内置摄像头。若拔插设备或更换电脑后编号发生变化，需要重新确认设备编号。
        </p>
      </section>
      <div class="image-grid two">
        <ImagePanel title="左图像" :src="frame?.images.left" /><ImagePanel
          title="右图像"
          :src="frame?.images.right"
        />
      </div>
      <section class="panel">
        <h2>标定参数</h2>
        <div class="toolbar">
          <label class="file-button"
            >导入已保存的标定文件<input
              type="file"
              accept=".json"
              @change="importCalibration" /></label
          ><el-button
            v-if="calib"
            @click="
              task(async () => {
                await api('/calibration', 'DELETE');
                calib = null;
              })
            "
            >清除当前使用的标定</el-button
          ><span v-if="calib"
            >{{ calib.image_size.join(" × ") }} px · 单位 m ·
            {{ calib.rectified ? "已校正图像参数" : "完整相机内外参" }}</span
          >
        </div>
      </section>
    </template>

    <template v-if="page === 1">
      <section class="panel">
        <h2>拍摄棋盘格，完成相机标定</h2>
        <div class="toolbar">
          <el-radio-group v-model="mode"
            ><el-radio-button value="offline">离线图像</el-radio-button
            ><el-radio-button value="camera"
              >摄像头</el-radio-button
            ></el-radio-group
          ><el-select
            v-if="mode === 'offline'"
            v-model="pairId"
            class="pair-select"
            ><el-option
              v-for="p in pairs"
              :key="p.id"
              :label="p.name"
              :value="p.id"
          /></el-select>
        </div>
        <div class="input-grid">
          <label
            >横向内部角点数<NumericInput
              help="数横向黑白方格内部的交点。例如 10 列方格对应 9 个内部角点。"
              v-model="board.cols"
              :min="3"
              :max="30" /></label
          ><label
            >纵向内部角点数<NumericInput
              help="数纵向内部交点。例如 7 行方格对应 6 个内部角点。"
              v-model="board.rows"
              :min="3"
              :max="30" /></label
          ><label
            >方格边长（米）<NumericInput
              help="填写实测边长，单位米。2.25 厘米应填 0.0225。"
              v-model="board.square_m"
              :min="0.0001"
              :max="0.5"
              :step="0.0005"
              :precision="4"
            /><small class="field-unit-note"
              >{{ (board.square_m * 100).toFixed(2) }} 厘米 /
              格；请按实际测量填写</small
            ></label
          >
        </div>
        <div class="toolbar">
          <el-checkbox v-if="mode === 'camera'" v-model="autoDetect"
            >自动识别棋盘格</el-checkbox
          ><el-button @click="detect">检查能否识别棋盘格</el-button
          ><el-button type="primary" @click="collect"
            >拍摄一组标定图像</el-button
          ><el-button
            type="success"
            :disabled="samples.length < 6"
            @click="solve"
            >执行标定（{{ samples.length }} 对）</el-button
          ><label class="file-button"
            >导入已有参数<input
              type="file"
              accept=".json"
              @change="importCalibration"
          /></label>
        </div>
        <p class="muted">
          至少 6 对，建议 15–25
          对，请按自己的棋盘格填写内部角点数量；覆盖视野不同位置、距离和倾斜方向。边长必须为实际测量值，标定
          拟合误差不等于实际测距误差。
        </p>
        <el-tag
          v-if="detectResult"
          :type="
            detectResult.left_found && detectResult.right_found
              ? 'success'
              : 'warning'
          "
          >左侧 {{ detectResult.left_found ? "找到" : "未找到" }} / 右侧
          {{ detectResult.right_found ? "找到" : "未找到" }}</el-tag
        >
      </section>
      <div class="image-grid two">
        <ImagePanel
          title="左目角点检测"
          :src="detectResult?.left || frame?.images.left"
        /><ImagePanel
          title="右目角点检测"
          :src="detectResult?.right || frame?.images.right"
        />
      </div>
      <section class="panel">
        <h2>已拍摄的标定图像 · {{ samples.length }}</h2>
        <el-table :data="samples"
          ><el-table-column prop="id" label="采集编号" /><el-table-column
            label="内部角点"
            width="140"
            ><template #default="{ row }"
              >{{ row.cols }} × {{ row.rows }}</template
            ></el-table-column
          ><el-table-column label="角点拟合误差（像素）" width="170"
            ><template #default="{ row }">{{
              calib?.sample_ids?.includes(row.id)
                ? calib.per_pair_rms[calib.sample_ids.indexOf(row.id)].toFixed(
                    4,
                  )
                : "尚未标定"
            }}</template></el-table-column
          ><el-table-column label="清晰度（左 / 右）" width="200"
            ><template #default="{ row }">{{
              row.sharpness.map((x: number) => x.toFixed(1)).join(" / ")
            }}</template></el-table-column
          ><el-table-column label="操作" width="180"
            ><template #default="{ row }"
              ><el-button
                link
                @click="
                  preview =
                    '/api/files/calibration_samples/' + row.id + '/left.png'
                "
                >预览</el-button
              ><el-button
                type="danger"
                link
                @click="
                  task(async () => {
                    await api('/calibration/samples/' + row.id, 'DELETE');
                    await refresh();
                  })
                "
                >删除</el-button
              ></template
            ></el-table-column
          ></el-table
        >
      </section>
      <section class="panel" v-if="calib">
        <h2>标定结果与立体校正</h2>
        <p>
          分辨率 {{ calib.image_size.join(" × ") }} · 双目拟合误差
          {{ calib.rms?.toFixed(4) ?? "外部导入，无误差报告" }} px
        </p>
        <p v-if="calib.mono_rms">
          单摄像头拟合误差（左 / 右）：{{
            calib.mono_rms.map((x: number) => x.toFixed(4)).join(" / ")
          }}
          px
        </p>
        <p v-if="calib.per_pair_rms">
          每组图像的角点拟合误差：{{
            calib.per_pair_rms.map((x: number) => x.toFixed(3)).join(" · ")
          }}
        </p>
        <div class="toolbar">
          <el-button
            :disabled="!frame"
            @click="
              task(async () => {
                rectify = await api('/frames/' + frame!.id + '/rectification');
              })
            "
            >对比校正前后的画面</el-button
          ><el-button @click="preview = JSON.stringify(calib, null, 2)"
            >查看详细标定参数</el-button
          >
        </div>
        <ImagePanel
          v-if="rectify"
          title="校正前 · 同名点应接近同一水平线"
          :src="rectify.before"
        /><ImagePanel v-if="rectify" title="校正后" :src="rectify.after" />
      </section>
    </template>

    <section v-if="page === 2" class="workspace-page depth-workspace">
      <div class="toolbar">
        <el-button type="primary" @click="cameraAction('live')"
          >开启实时处理</el-button
        ><el-button @click="cameraAction('pause')">暂停采集</el-button
        ><el-button @click="cameraAction('resume')">继续采集</el-button
        ><el-button @click="processPair" :disabled="!pairId"
          >重算离线图像</el-button
        ><el-button
          :disabled="!frame"
          @click="
            task(async () => {
              await api('/frames/' + frame!.id + '/save', 'POST');
              await refresh();
              ElMessage.success('已保存左右图像、显示图和原始距离数据');
            })
          "
          >保存当前结果</el-button
        >
      </div>
      <div class="depth-layout">
        <div class="depth-visuals">
          <div class="image-grid">
            <ImagePanel
              title="左摄像头画面（已校正）"
              :src="frame?.images.left"
            /><ImagePanel
              title="右摄像头画面（已校正）"
              :src="frame?.images.right"
            /><ImagePanel
              title="视差图"
              hint="单位 px · 灰度"
              :src="frame?.images.disparity_view"
            /><ImagePanel
              title="实际深度图"
              :hint="
                frame?.metric ? '单位 m · 算法估计' : '未标定，禁止输出实际距离'
              "
              :src="frame?.metric ? frame.images.depth_view : undefined"
            />
          </div>
          <div class="depth-legend">
            <span>{{ frame?.depth_range[0] ?? settings.min_depth }} m</span>
            <div></div>
            <span>{{ frame?.depth_range[1] ?? settings.max_depth }} m</span
            ><span>黑色：无效 / 超出范围</span>
          </div>
        </div>
        <section class="panel parameter-panel">
          <div class="parameter-scroll">
            <h2>深度计算设置</h2>
            <el-button @click="resetMatchSettings">恢复默认参数</el-button>
            <p class="muted">
              先计算左右画面的视差，再通过 WLS
              保边平滑生成深度。调整参数后点击“应用并计算”。
            </p>
            <el-checkbox v-model="settings.wls_enabled"
              >启用 WLS 保边视差优化（推荐）</el-checkbox
            >
            <label v-if="settings.wls_enabled"
              >WLS 平滑强度<NumericInput
                v-model="settings.wls_lambda"
                :min="100"
                :max="100000"
                :step="100"
                help="越大会更强地传播平滑结果，也可能拉伸三维表面。当前建议从 100 开始，按几何效果对比调整。"
            /></label>
            <label v-if="settings.wls_enabled"
              >WLS 边缘敏感度<NumericInput
                v-model="settings.wls_sigma"
                :min="0.3"
                :max="3"
                :step="0.1"
                :precision="1"
                help="越小越保留弱对比边缘；默认 0.6。调大可能跨越边界，把不同深度连成薄片。"
            /></label>
            <p class="muted">
              平滑可以改善连续表面，但无法保证无纹理或遮挡区域的准确性。空间测量会单独检查匹配可靠性。
            </p>
            <label
              >计算方式<el-select v-model="settings.algorithm"
                ><el-option label="SGBM（推荐）" value="SGBM" /><el-option
                  label="BM（基础）"
                  value="BM" /></el-select></label
            ><label
              >视差起点（像素）<NumericInput
                help="通常保持 0；只有明确知道视差范围时才调整。"
                v-model="settings.min_disparity"
                :min="0"
                :max="256" /></label
            ><label
              >视差搜索范围（像素）<NumericInput
                help="必须是 16 的倍数。扩大范围可以搜索更大的视差，但计算更慢，左侧无效边带也会变宽。"
                v-model="settings.num_disparities"
                :min="16"
                :max="512"
                :step="16"
                step-strictly /></label
            ><label
              >匹配窗口大小<NumericInput
                help="必须是奇数。窗口较大通常更平滑，但会丢失小物体和边缘细节。"
                v-model="settings.block_size"
                :min="5"
                :max="51"
                :step="2" /></label
            ><label
              >匹配严格程度<NumericInput
                help="数值越大越严格，可能减少错误匹配，也会留下更多无效区域。"
                v-model="settings.uniqueness"
                :min="0"
                :max="100" /></label
            ><label
              >小噪点过滤范围<NumericInput
                help="过滤小块孤立的匹配结果；0 表示关闭此项过滤。"
                v-model="settings.speckle_window"
                :min="0"
                :max="1000"
                :step="10" /></label
            ><label
              >噪点判定容差<NumericInput
                help="配合小噪点过滤使用，一般先保留默认值。"
                v-model="settings.speckle_range"
                :min="0"
                :max="32" /></label
            ><label
              >最近显示距离（米）<NumericInput
                help="只保留该距离之后的有效深度。黑色区域没有可用深度。"
                v-model="settings.min_depth"
                :min="0.01"
                :step="0.1" /></label
            ><label
              >最远显示距离（米）<NumericInput
                help="只保留该距离之前的有效深度；改变范围也会改变颜色图例。"
                v-model="settings.max_depth"
                :min="0.1"
                :max="1000"
                :step="0.5"
            /></label>
          </div>
          <div class="parameter-actions">
            <el-button type="primary" @click="applySettings"
              >应用并计算</el-button
            >
          </div>
        </section>
      </div>
      <div class="telemetry" v-if="frame">
        <span>输入 {{ frame.width }} × {{ frame.height }}</span
        ><span
          >采集
          {{
            frame.source === "offline"
              ? "离线图像"
              : status.camera.paused
                ? "已暂停"
                : frame.capture_fps?.toFixed(1) + " FPS"
          }}</span
        ><span
          >处理
          {{
            frame.processing_fps === null
              ? "单帧"
              : frame.processing_fps.toFixed(1) + " FPS"
          }}</span
        ><span>{{ frame.processing_ms.toFixed(1) }} ms / 帧</span
        ><span>时间差 {{ frame.skew_ms?.toFixed(2) ?? "不适用" }} ms</span
        ><span>有深度估计 {{ (frame.valid_ratio * 100).toFixed(1) }}%</span
        ><span v-if="frame.quality?.measurement_valid_ratio != null"
          >独立匹配支持
          {{ (frame.quality.measurement_valid_ratio * 100).toFixed(1) }}%</span
        ><span class="mono">帧 {{ frame.id.slice(0, 8) }}</span>
      </div>
    </section>

    <template v-if="page === 3">
      <section class="panel">
        <div class="toolbar">
          <el-button type="primary" :disabled="!frame" @click="freeze"
            >定格当前画面，开始测量</el-button
          ><el-radio-group
            v-model="measureMode"
            @change="
              selected = [];
              measurement = null;
            "
            ><el-radio-button value="point">单点测距</el-radio-button
            ><el-radio-button value="distance">两点距离</el-radio-button
            ><el-radio-button value="region"
              >矩形区域</el-radio-button
            ></el-radio-group
          ><el-button
            @click="
              selected = [];
              measurement = null;
            "
            >清除测量</el-button
          ><label class="inline-label"
            >距离提醒值（米）<NumericInput
              help="当选中位置的深度低于此值时提醒；它不是两点之间的长度阈值。"
              v-model="warning"
              :min="0.01"
              :step="0.1"
          /></label>
        </div>
        <p class="muted">
          先点击“定格当前画面”，再点击图像选择位置。测两点距离时依次点击两点；测区域时点击矩形的两个对角。没有有效深度的位置无法测量。
        </p>
        <div class="measurement-stage" v-if="frozen">
          <div class="measure-image-wrap">
            <img
              ref="measurementImage"
              :src="frozen.images.left"
              @click="clickMeasure"
              alt="冻结的左摄像头画面（已校正）"
            /><svg
              v-if="selected.length === 2"
              class="measurement-overlay"
              :viewBox="`0 0 ${frozen.width} ${frozen.height}`"
            >
              <rect
                v-if="measureMode === 'region'"
                :x="Math.min(selected[0][0], selected[1][0])"
                :y="Math.min(selected[0][1], selected[1][1])"
                :width="Math.abs(selected[1][0] - selected[0][0])"
                :height="Math.abs(selected[1][1] - selected[0][1])"
                fill="#2469dc33"
                stroke="#f7c857"
                stroke-width="3"
              />
              <line
                v-else
                :x1="selected[0][0]"
                :y1="selected[0][1]"
                :x2="selected[1][0]"
                :y2="selected[1][1]"
                stroke="#f7c857"
                stroke-width="3"
              /></svg
            ><span
              class="marker"
              v-for="(p, i) in selected"
              :key="i"
              :style="{
                left: (p[0] / frozen.width) * 100 + '%',
                top: (p[1] / frozen.height) * 100 + '%',
              }"
              >{{ i + 1 }}</span
            >
          </div>
        </div>
        <div class="empty" v-else>请先定格画面，再点击图像开始测量</div>
        <p v-if="frozen" class="mono">
          冻结帧 {{ frozen.id }} · {{ frozen.width }} × {{ frozen.height }}
        </p>
      </section>
      <section class="panel" v-if="measurement">
        <h2>测量结果 · 米</h2>
        <el-alert
          v-if="measurement.warning"
          title="所选位置比距离提醒值更近，这不是测量失败"
          type="error"
          :closable="false"
        />
        <p v-for="(p, i) in measurement.points_m" :key="i">
          点 {{ Number(i) + 1 }}：X {{ p[0].toFixed(4) }} · Y
          {{ p[1].toFixed(4) }} · Z {{ p[2].toFixed(4) }} m
        </p>
        <p v-if="measurement.distance_m !== null" class="result-number">
          空间距离 {{ measurement.distance_m.toFixed(4) }} m
        </p>
        <p v-if="measurement.region">
          有效像素 {{ measurement.region.count }} · 中位深度
          {{ measurement.region.median_m.toFixed(4) }} m · 最近
          {{ measurement.region.nearest_m.toFixed(4) }} m · 最远
          {{ measurement.region.farthest_m.toFixed(4) }} m
        </p>
      </section>
    </template>

    <section v-if="page === 4" class="workspace-page cloud-workspace">
      <div class="cloud-layout">
        <CloudViewer :cloud="cloud" :size="cloudSize" :mode="cloudMode" :show-all-button="true" :show-center-button="false" :display-limit="cloudRenderLimit" />
        <section class="panel parameter-panel">
          <div class="parameter-scroll">
            <div class="cloud-capture-panel">
              <div>
                <h2>预览与拍摄</h2>
                <p class="muted">
                  调整摄像头后直接拍摄。拖动左侧点云只改变观察角度，不会采集新图像。
                </p>
                <div class="toolbar">
                  <el-button
                    @click="resumeCloudPreview"
                    :disabled="mode !== 'camera'"
                    >开启 / 恢复实时预览</el-button
                  ><el-button type="primary" @click="makeCloud">{{
                    mode === "camera"
                      ? "拍摄最新画面并生成点云"
                      : "用当前离线图像生成点云"
                  }}</el-button>
                  <el-button @click="loadLatestCloud">载入最近保存的点云</el-button>
                </div>
                <p class="muted">
                  {{
                    freezeLock
                      ? "当前画面已定格，可恢复预览或直接重新拍摄。"
                      : "预览随实时画面更新；下方点云不会自动替换。"
                  }}
                </p>
                <p v-if="cloudSource" class="muted">
                  左侧点云来源：{{
                    cloudSource.source === "camera" ? "摄像头采集" : "离线图像"
                  }}
                  · {{ cloudSource.width }} × {{ cloudSource.height }} ·
                  图像编号
                  {{ cloudSource.id.slice(0, 8) }}
                </p>
                <p v-else-if="savedCloudImage && cloud" class="muted">左侧点云来源：已保存点云 · {{ cloud.id?.slice(0, 8) }}</p>
              </div>
              <ImagePanel
                :title="savedCloudImage ? '已保存点云对应图像' : freezeLock ? '当前定格画面' : '当前实时预览'"
                :src="savedCloudImage || frame?.images.left"
              />
            </div>

            <h2>三维点云设置</h2>

            <p class="muted">
              点云包含 WLS
              平滑估计；平滑的颜色不代表几何准确。可以切回“相机原视角”对照原图，旋转后观察深度结构。
            </p>
            <el-alert
              v-if="cloud?.source_quality && cloud.source_quality.source_points"
              :closable="false"
              type="info"
              :title="
                '生成时的源点云：' +
                (
                  (cloud.source_quality.supported_points /
                    cloud.source_quality.source_points) *
                  100
                ).toFixed(1) +
                '% 有独立匹配支持，' +
                (
                  (cloud.source_quality.estimated_points /
                    cloud.source_quality.source_points) *
                  100
                ).toFixed(1) +
                '% 为平滑估计。点多不等于测量可靠。'
              "
            />
            <p v-if="cloud">
              当前 {{ cloud.count.toLocaleString() }} 点<span
                v-if="cloud.before"
              >
                · 处理前 {{ cloud.before.toLocaleString() }} 点</span
              >
            </p>
            <label>显示模式<el-select v-model="cloudDisplayMode">
              <el-option label="完整点云（默认）" value="full" />
              <el-option label="低密度预览（最多 12 万点）" value="preview" />
            </el-select></label>
            <label>显示密度：{{ cloudDensity }}%<el-slider v-model="cloudDensity" :min="10" :max="100" :step="5" /></label>
            <p class="muted" v-if="cloud">当前显示 {{ cloudRenderLimit.toLocaleString() }} / {{ cloud.count.toLocaleString() }} 点。密度和点大小调整即时生效，无需重新拍摄。</p>
            <label
              >着色<el-select v-model="cloudMode"
                ><el-option label="原图颜色" value="rgb" /><el-option
                  label="深度"
                  value="depth" /></el-select></label
            ><label
              >显示点大小（相对）<el-slider
                v-model="cloudSize"
                :min="0.5"
                :max="6"
                :step="0.1" /></label
            ><label
              >采样间距（米）<NumericInput
                help="0.005 米等于 5 毫米。间距越大，点越少、细节越少；0 表示不降采样。"
                v-model="cloudFilter.voxel"
                :min="0"
                :max="1"
                :step="0.001"
                :precision="3" /></label
            ><label
              >保留的最近距离（米）<NumericInput
                help="删除比这个距离更近的点。若裁掉了目标，可以恢复原始点云。"
                v-model="cloudFilter.z_min"
                :min="0"
                :step="0.1" /></label
            ><label
              >保留的最远距离（米）<NumericInput
                help="删除更远的背景点，例如缩小到 1 米可尝试保留近处物体。"
                v-model="cloudFilter.z_max"
                :min="0.01"
                :step="0.5" /></label
            ><el-checkbox v-model="cloudFilter.outliers"
              >清除孤立噪点</el-checkbox
            ><el-checkbox v-model="cloudFilter.plane"
              >移除最大平面（可能移除桌面或棋盘）</el-checkbox
            ><el-button :disabled="!cloud?.id" @click="filterCloud"
              >应用筛选与精简</el-button
            ><el-button
              :disabled="!cloud?.id"
              @click="restoreCloud"
              >撤销处理，恢复原始点云</el-button
            ><a
              v-if="cloud?.id"
              :href="'/api/clouds/' + cloud.id + '/export'"
              class="download"
              >导出彩色 PLY</a
            >
            <p class="muted">
              显示密度与点大小只改变预览，不补点、不修改深度或导出数据。坐标：X 向右、Y
              向下、Z 向前，单位米。
            </p>
          </div>
        </section>
      </div>
    </section>

    <template v-if="page === 5">
      <section class="panel scan-task-panel">
        <h2>新建 / 恢复扫描任务</h2>
        <div class="scan-restore-row">
          <label class="scan-restore-field">
            <span>恢复上次任务</span>
            <el-select :model-value="scan?.id" placeholder="点击选择已保存的任务" :disabled="busy" @change="restoreScan">
              <el-option v-for="s in scans.filter((s) => s.mode === 'moving_camera')" :key="s.id"
                :label="s.name + ' · ' + (s.candidates?.length ?? s.views.length) + ' 张图片 · ' + s.id.slice(0, 6)" :value="s.id" />
            </el-select>
          </label>
          <p class="muted">照片和任务会保留。选择已有任务后，可继续采集或统一处理，无需重新创建。</p>
        </div>
        <details class="scan-new-task" :open="!scan">
          <summary>创建新任务</summary>
        <div class="input-grid">
          <label>任务名称<el-input v-model="scanName" /></label>
          <label
            >保留的最近距离（米）<NumericInput
              v-model="scanNear"
              :min="0.05"
              :max="100"
              :step="0.05"
              help="用于保留目标并自动计算扫描所需的视差搜索范围；请填写物体可能达到的最近距离。"
          /></label>
          <label
            >保留的最远距离（米）<NumericInput
              v-model="scanFar"
              :min="0.1"
              :max="100"
              :step="0.1"
              help="设为略大于物体距离，减少远处背景。每张还需在图上选取物体。"
          /></label>
        </div>
          <el-button type="primary" :disabled="busy" @click="createScan">创建扫描任务</el-button>
          <p class="muted">物体和背景不动，移动整台双目摄像头。相邻图片保留足够重叠，停稳后拍摄。</p>
        </details>
      </section>
      <template v-if="scan">
        <section class="panel scan-workspace">
          <div class="scan-workspace-heading">
            <h2>{{ scan.name }}</h2>
            <span class="scan-photo-count">已保存 {{ scan.candidates?.length || 0 }} 张</span>
          </div>
          <div class="scan-capture-grid">
            <section class="scan-live-panel">
              <h3>{{ scanFrozen ? '查看图片 / 修改物体选框' : '实时取景' }}</h3>
              <div class="scan-preview-stage">
            <div class="scan-image-select" :style="{ '--scan-aspect': ((scanFrozen || scanPreview || frame)?.width || 640) / ((scanFrozen || scanPreview || frame)?.height || 480) }">
              <img
                v-if="scanFrozen?.images.left || scanPreview?.images.left || frame?.images.left"
                :src="scanFrozen?.images.left || scanPreview?.images.left || frame?.images.left"
                alt="扫描目标选择"
                @click="selectScanRegion"
                draggable="false"
              />
              <div
                v-if="scanFrozen && scanRegion"
                class="scan-target-box"
                :style="{
                  left: scanRegion[0] * 100 + '%',
                  top: scanRegion[1] * 100 + '%',
                  width: (scanRegion[2] - scanRegion[0]) * 100 + '%',
                  height: (scanRegion[3] - scanRegion[1]) * 100 + '%',
                }"
              ></div>
              <span
                v-if="scanFrozen && scanCorners.length === 1"
                class="scan-target-mark"
                :style="{
                  left: scanCorners[0][0] * 100 + '%',
                  top: scanCorners[0][1] * 100 + '%',
                }"
                >+</span
              >
            </div>
                <div v-if="!scanFrozen?.images.left && !scanPreview?.images.left && !frame?.images.left" class="scan-preview-empty">点击下方“开启 / 继续预览”查看摄像头画面。</div>
              </div>
              <div class="toolbar scan-preview-actions">
            <el-button :disabled="busy || scan.batch?.state === 'running'" @click="resumeScan">开启 / 继续预览</el-button>
            <el-button type="primary" :disabled="busy || scan.batch?.state === 'running' || !scanPreviewActive || !previewFresh" @click="freezeScan">拍摄并保存候选</el-button>
            <el-button v-if="scanFrozen" :disabled="busy || scan.batch?.state === 'running' || !scanRegion" @click="captureView">保存物体选框</el-button>

              </div>
              <p class="muted scan-preview-help">{{ scanFrozen ? '点击物体区域的两个对角，再保存选框。原图已经保留。' : scanPreviewActive ? '停稳后点击拍摄，画面会继续预览；已拍照片统一放在下方。' : '点击开启预览，再停稳拍摄。无需等待定位成功。' }}</p>
            </section>
            <section class="scan-result-panel">
              <h3>{{ scan.fused ? '融合结果' : '视角预览（尚未融合）' }}</h3>
              <div class="scan-result-stage">
                <template v-if="scanCloud || scanModel">
          <CloudViewer
            :cloud="scanCloud"
            :focus-subject="true"
            :size="2"
            mode="rgb"
            :model-url="scanModel"
          />
                </template>
                <div v-else class="scan-result-empty">先采集图片，再点击下方“统一处理并融合”。<br />生成的点云会显示在这里。</div>
              </div>
          <div class="toolbar" v-if="scan.fused">
            <el-button @click="task(async () => { scanCloud = await api('/scans/' + scan.id + '/cloud'); scanModel = ''; })">查看融合点云</el-button>
            <a class="download" :href="'/api/files/scans/' + scan.id + '/fused.ply'">导出融合点云</a>
            <el-button v-if="scan.texture_model" @click="scanModel = scan.texture_model.preview">查看纹理模型</el-button>
            <a class="download" v-if="scan.texture_model" :href="scan.texture_model.download">导出纹理模型 ZIP</a>
            <a class="download" v-if="files.some(f => f.path === 'scans/' + scan.id + '/mesh.ply')" :href="'/api/files/scans/' + scan.id + '/mesh.ply'">导出网格 PLY</a>
          </div>
            </section>
          </div>
        </section>
        <section class="panel scan-photo-panel">
          <div class="scan-photo-heading">
            <h2>已拍照片 · {{ scan.candidates?.length || 0 }} 张</h2>
            <div class="toolbar scan-process-actions">
            <el-button type="success" :disabled="busy || scan.batch?.state === 'running' || !scan.candidates?.length" @click="fuse">统一处理并融合</el-button>
            <el-button :loading="meshBuilding" :disabled="busy || scan.batch?.state === 'running' || !scan.fused" @click="task(async () => {
              meshBuilding = true;
              try {
              const result = await api('/scans/' + scan.id + '/mesh', 'POST');
              scanModel = result.preview;
              scan.texture_model = result;
              await refresh();
              ElMessage.success('纹理模型已生成，可旋转查看或导出 ZIP。');
              } finally { meshBuilding = false; }
            })">生成照片纹理模型</el-button>

            </div>
          </div>
          <p class="muted">先拍摄 8～15 张相互重叠的视角，再统一处理。默认使用整幅画面；只重建物体时，可点“查看 / 选框”。未采用的照片会显示原因，原图保留。</p>
          <p v-if="scan.texture_model" class="muted">照片纹理来自已采用视角的原始图像。连续网格是表面估计，缺失区域和几何误差仍可能存在；融合点云保留。</p>
          <p v-if="meshBuilding" class="muted">正在生成网格与照片纹理，请稍候，不必重复点击。</p>
          <section v-if="scan.batch" class="scan-diagnostic" aria-live="polite">
            <el-alert :closable="false" :type="scan.batch.state === 'failed' ? 'error' : scan.fused ? 'success' : 'info'"
              :title="scan.batch.message" />
            <el-progress v-if="scan.batch.state === 'running'" :percentage="Math.min(100, Math.round(100 * (scan.batch.done || 0) / Math.max(scan.batch.total || 1, 1)))" />
            <p class="muted">采用的视角必须属于同一组可靠连接，并通过位姿、重叠和误差检查。互不相连的视角组不会强行拼接。</p>
          </section>
          <el-table :data="scan.candidates || []" :max-height="460" empty-text="还没有候选图片，开启预览后拍摄即可。">
            <el-table-column label="候选" width="130"><template #default="scope">
              <span>图片 {{ scope.$index + 1 }}</span><br />
              <img class="scan-candidate-thumb" :src="candidateThumb(scope.row)" alt="候选缩略图" />
            </template></el-table-column>
            <el-table-column label="状态" width="100"><template #default="scope">
              <el-tag :type="scope.row.status === 'accepted' ? 'success' : scope.row.status === 'rejected' ? 'warning' : 'info'">{{ candidateStatusLabels[scope.row.status] || scope.row.status }}</el-tag>
            </template></el-table-column>
            <el-table-column label="独立深度定位点" width="140"><template #default="scope">{{ scope.row.quality?.reliable_features ?? '待计算' }}</template></el-table-column>
            <el-table-column prop="reason" label="处理说明 / 未采用原因" min-width="280" />
            <el-table-column label="操作" width="240"><template #default="scope">
              <el-button size="small" :disabled="busy || scan.batch?.state === 'running'" @click="editScanCandidate(scope.row.id)">查看 / 选框</el-button>
              <el-button v-if="scope.row.status === 'accepted' && scope.row.view_id" size="small" :disabled="busy || scan.batch?.state === 'running'" @click="task(async () => {
                scanCloud = await api('/scans/' + scan.id + '/cloud?view_id=' + scope.row.view_id);
                scanModel = '';
              })">点云</el-button>
              <el-button size="small" :disabled="busy || scan.batch?.state === 'running'" @click="removeScanCandidate(scope.row.id)">移除</el-button>
            </template></el-table-column>
          </el-table>
        </section>
      </template>
    </template>

    <template v-if="page === 6"
      ><section class="panel">
        <div class="toolbar">
          <el-input
            v-model="fileSearch"
            placeholder="按路径筛选：calibrations / frames / clouds / scans"
            clearable
          /><el-button @click="task(refresh)">刷新列表</el-button>
        </div>
        <p class="muted">
          浮点视差、深度和三维坐标保存于 metric.npz；PNG
          用于预览，不能替代原始米制深度。删除任务关联文件可能使任务无法恢复。
        </p>
        <el-table :data="visibleFiles" :max-height="650"
          ><el-table-column
            prop="path"
            label="已保存的文件"
            min-width="350"
          /><el-table-column label="大小" width="130"
            ><template #default="{ row }"
              >{{ (row.size / 1024).toFixed(1) }} KB</template
            ></el-table-column
          ><el-table-column label="操作" width="250"
            ><template #default="{ row }"
              ><el-button link @click="inspectFile(row.path)">预览</el-button
              ><a :href="'/api/files/' + row.path" class="table-link">导出</a
              ><el-button
                v-if="row.path.startsWith('calibrations/')"
                link
                @click="
                  task(async () => {
                    calib = await api(
                      '/calibration/import',
                      'POST',
                      await api('/files/' + row.path),
                    );
                    ElMessage.success('已载入，请重新计算图像');
                  })
                "
                >载入</el-button
              ><el-button link type="danger" @click="deleteFile(row.path)"
                >删除</el-button
              ></template
            ></el-table-column
          ></el-table
        >
      </section></template
    >
    <footer v-if="page !== 2 && page !== 4">
      Binocular Stereo ·
      {{
        frame
          ? `当前数据 ${frame.source === "camera" ? "实时摄像头" : "离线图像"} / 帧 ${frame.id.slice(0, 8)}`
          : "等待真实输入数据"
      }}
    </footer>
  </main>
  <el-dialog
    :model-value="!!modelPreview"
    title="三维文件预览"
    width="90%"
    @close="modelPreview = ''"
    destroy-on-close
    ><CloudViewer :cloud="null" :size="2" mode="rgb" :model-url="modelPreview"
  /></el-dialog>
  <el-dialog
    :model-value="!!preview"
    title="数据预览"
    width="80%"
    @close="preview = ''"
    destroy-on-close
    ><img
      v-if="preview.startsWith('/api/')"
      :src="preview"
      class="preview-image"
    />
    <pre v-else>{{ preview }}</pre>
  </el-dialog>
</template>
