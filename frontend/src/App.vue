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
  type Frame,
  type Cloud,
} from "./api";
import ImagePanel from "./components/ImagePanel.vue";
import CloudViewer from "./components/CloudViewer.vue";
import ScanPhotos from "./components/ScanPhotos.vue";
// Stable workflow keys keep shared page behavior unchanged when navigation entries are removed.
const pageIds = [0, 1, 2, 4, 5, 6];
const pages: Record<number, string> = {
  0: "设备连接", 1: "相机标定", 2: "实时深度感知",
  4: "三维点云", 5: "多视角重建", 6: "数据管理",
};
// Live packets and explicitly pinned scan images have separate lifetimes.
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
const scanCaptureOpen = ref(false), scanCreateOpen = ref(false), scanPhotosOpen = ref(false);
const scanEditorOpen = ref(false), scanViewId = ref(""), scanResultError = ref("");
const scanStats = computed(() => {
  const candidates = scan.value?.candidates || [];
  return {
    total: candidates.length,
    accepted: candidates.filter((item: any) => item.status === "accepted").length,
    rejected: candidates.filter((item: any) => item.status === "rejected").length,
  };
});
const scanStateLabel = computed(() => {
  if (!scan.value) return "未选择任务";
  if (scan.value.batch?.state === "running") return "正在处理";
  if (scan.value.batch?.state === "failed") return "处理失败";
  if (scan.value.fused) return "已完成";
  if (scan.value.batch?.state === "complete") return "未形成融合结果";
  return scanStats.value.total ? "待统一处理" : "待采集";
});
const scanFusionCount = computed(() => scan.value?.fused
  ? scan.value.result?.point_count ?? (!scanViewId.value && scanCloud.value ? scanCloud.value.count : scan.value.batch?.confirmed_surface_points)
  : null);
const scanPreview = ref<Frame | null>(null);
const scanPreviewActive = ref(false);
const scanSelectionId = ref("");
const previewFresh = ref(false);
let previewTimer: ReturnType<typeof setInterval> | undefined;
let previewVersion = 0;
let previewRequest = false;
let previewReceivedAt = 0;
/** Translate known service errors into actionable Chinese messages. */
function friendlyError(message: string): string {
  // Translate known acquisition errors while retaining unknown diagnostic messages.
  if (message.includes("No camera frame available"))
    return "还没有摄像头画面，请先到设备连接页连接摄像头。";
  if (message.includes("Stop capture before probing"))
    return "请先断开摄像头，再查找可用设备。";
  if (message.includes("Calibration resolution does not match"))
    return "当前画面尺寸与标定不一致，请恢复标定时的分辨率，或重新标定。";
  if (message.includes("Frame expired"))
    return "这张定格画面已过期，请重新定格后再操作。";
  if (message.includes("calibration image pair was already collected"))
    return "这组标定图像已采集，原图已保留，请更换图像。";
  if (message.includes("All calibration pairs must have identical resolution"))
    return "所有标定图像对必须具有相同分辨率。";
  if (message.includes("sample no longer matches board settings"))
    return "已有样本与当前角点设置不匹配，请恢复设置或移除不匹配样本。";
  if (message.includes("Both cameras must detect"))
    return "左右画面都需要识别出完整棋盘格，请调整位置并保持静止。";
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
const pageGuides: Record<number, string> = {
  4: "从深度生成三维点云，旋转查看，按需精简并导出。",
  6: "预览、下载和管理保存在本机的图像、标定与三维文件。",
};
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
const scanModelMode = ref("points");
const scanCloud = ref<Cloud | null>(null),
  // Scan sprite size changes only the viewer; stored and exported points stay unchanged.
  scanPointSize = ref(2),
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
// The shared packet lock is also used by single-frame cloud capture.
const freezeLock = ref(false);
const preview = ref(""), fileSearch = ref(""), batchResult = ref<any[]>([]);
const modelPreview = ref(""), autoDetect = ref(true);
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
    ElMessage.error({
      message:
        e instanceof ApiError && e.detail
          ? e.detail.message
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
    if (m.type === "frame" && !freezeLock.value && mode.value === "camera" && m.frame.source === "camera") frame.value = m.frame;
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
      status.value.camera.running &&
      !status.value.camera.paused && !detectPending
    ) {
      try {
        await checkCorners();
      } catch {}
    }
  }, 1200);
  await task(async () => {
    const s = await api("/status");
    status.value = s;
    Object.assign(settings, s.settings);
    await refresh();
    if (s.frame_id) {
      const latest = await api("/frames/latest");
      if (latest.source === mode.value) frame.value = latest;
    }
  });
  // A scan-only link opens an existing result without changing other startup workflows.
  const requestedScan = new URLSearchParams(location.search).get("scan");
  if (requestedScan && scans.value.some(item => item.id === requestedScan)) {
    changePage(5);
    await restoreScan(requestedScan);
  }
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
/** Import raw pairs through the existing upload endpoint; calibration import also collects observations. */
async function upload() {
  await task(async () => {
    if (!leftUploads.value.length || leftUploads.value.length !== rightUploads.value.length)
      throw new Error("请选择数量相等的左右图像，文件名自然排序配对。");
    const d = new FormData();
    leftUploads.value.forEach(f => d.append("left", f));
    rightUploads.value.forEach(f => d.append("right", f));
    const imported = await api("/pairs", "POST", d);
    await selectOffline(imported[0].id);
    let accepted = 0;
    const rejected: string[] = [];
    if (importTarget.value === "calibration") {
      for (const pair of imported) {
        try {
          await api("/calibration/samples", "POST", { ...board, pair_id: pair.id });
          accepted++;
        } catch (e) { rejected.push(`${pair.name}: ${friendlyError((e as Error).message)}`); }
      }
    }
    await refresh();
    importReport.value = rejected;
    if (!rejected.length) importOpen.value = false;
    ElMessage.success(importTarget.value === "calibration"
      ? `已采集 ${accepted}/${imported.length} 对；所有原图已保存。`
      : `已导入 ${imported.length} 对图像`);
  });
}
/** Compute depth for the currently selected offline stereo pair. */
async function processPair() {
  await task(async () => {
    if (!pairId.value) throw new Error("请先导入并选择图像对");
    await selectOffline(pairId.value);
    await api("/settings", "PUT", settings);
    frame.value = await api(`/pairs/${pairId.value}/process`, "POST");
    ElMessage.success("处理完成");
  });
}
/** Send a capture control action and refresh camera state. */
async function cameraAction(action: string) {
  await task(async () => {
    if (action === "start") {
      resetInputPreview();
      mode.value = "camera";
      await api("/settings", "PUT", settings);
      status.value = await api("/camera/start", "POST", camera);
    } else {
      if (action === "live" || action === "resume") {
        freezeLock.value = false;
        mode.value = "camera";
      }
      status.value = await api(`/camera/${action}`, "POST");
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
  (e.target as HTMLInputElement).value = "";
  await task(async () => {
    calib.value = await api(
      "/calibration/import",
      "POST",
      JSON.parse(await f.text()),
    );
    await refresh();
    rectify.value = null;
    ElMessage.success("已导入标定参数，请重新处理图像");
  });
}
// Offline calibration needs a pair identifier; camera calibration uses the current capture.
const boardRequest = () => ({
  ...board,
  ...(mode.value === "offline" ? { pair_id: pairId.value } : {}),
});
// Setup pages share the application's source, while raw offline previews need no depth calculation.
const importOpen = ref(false), importTarget = ref<"images" | "calibration">("images");
const importReport = ref<string[]>([]), samplePreview = ref<any>(null);
let inputVersion = 0, detectPending = false;
const selectedPair = computed(() => pairs.value.find(p => p.id === pairId.value));
const sourceImages = computed(() => mode.value === "offline" && pairId.value
  ? { left: `/api/files/pairs/${pairId.value}/left.png`, right: `/api/files/pairs/${pairId.value}/right.png` }
  : frame.value?.source === "camera" ? frame.value.images : {});
const inputReady = computed(() => mode.value === "offline" ? !!selectedPair.value
  : !!status.value.camera?.running && !status.value.camera.paused &&
    !!status.value.camera.frame_size && !status.value.camera.error);
const sourceLabel = computed(() => mode.value === "offline" ? "离线图像"
  : !status.value.camera?.running ? "未连接" : status.value.camera.paused ? "已暂停"
  : status.value.live ? "实时采集" : "画面已定格");
/** Invalidate old overlays and in-flight detection responses when input changes. */
function resetInputPreview() {
  inputVersion++;
  detectResult.value = null;
  rectify.value = null;
  frame.value = null;
  freezeLock.value = false;
}
watch([mode, pairId, () => board.cols, () => board.rows, () => board.square_m], () => {
  inputVersion++;
  detectResult.value = null;
  rectify.value = null;
}, { flush: "sync" });
/** Release the physical camera before showing an offline pair. */
async function selectOffline(id: string) {
  status.value = await api("/camera/stop", "POST");
  resetInputPreview();
  mode.value = "offline";
  pairId.value = id;
}
/** Switch existing pairs without recomputing depth or mixing source frames. */
async function changePair(id: string) {
  await task(async () => { await selectOffline(id); });
}
/** Open one shared import workflow; cancelling leaves the active source unchanged. */
function openImport(target: "images" | "calibration") {
  importTarget.value = target;
  leftUploads.value = [];
  rightUploads.value = [];
  importReport.value = [];
  importOpen.value = true;
}
/** Keep only detection results belonging to the current source and board settings. */
async function checkCorners() {
  if (detectPending || !inputReady.value) return;
  const version = inputVersion;
  detectPending = true;
  try {
    const result = await api("/calibration/detect", "POST", boardRequest());
    if (version === inputVersion && alive) detectResult.value = result;
  } finally { detectPending = false; }
}
/** Display missing external error reports without inventing numeric measurements. */
function pixelError(value: unknown) {
  return typeof value === "number" && Number.isFinite(value) ? `${value.toFixed(4)} px` : "—";
}
/** Resolve each displayed sample's error using its original stored identifier. */
function sampleError(id: string) {
  const index = calib.value?.sample_ids?.indexOf(id) ?? -1;
  return index < 0 ? "未参与当前标定" : pixelError(calib.value?.per_pair_rms?.[index]);
}
/** Clear only the active calibration through the existing endpoint. */
async function clearCalibration() {
  await task(async () => {
    const confirmed = await ElMessageBox.confirm("清除当前使用的标定？已保存的标定文件和采集图像会保留。", "清除标定", { type: "warning" }).catch(() => false);
    if (!confirmed) return;
    await api("/calibration", "DELETE");
    calib.value = null;
    rectify.value = null;
  });
}
/** Compare the current raw input using the existing processing and rectification endpoints. */
async function compareRectification() {
  await task(async () => {
    if (mode.value === "offline") {
      frame.value = await api(`/pairs/${pairId.value}/process`, "POST");
    } else {
      const current = await api("/frames/latest");
      if (current.source !== "camera") throw new Error("请先连接摄像头并等待新画面。");
      frame.value = current;
    }
    rectify.value = await api(`/frames/${frame.value!.id}/rectification`);
  });
}
/** Preserve batch processing behind the secondary image-import entry. */
async function processAllPairs() {
  await task(async () => {
    if (!pairs.value.length) return;
    await selectOffline(pairId.value || pairs.value[0].id);
    await api("/settings", "PUT", settings);
    batchResult.value = await api("/pairs/batch/process", "POST", { ids: pairs.value.map(p => p.id) });
    await refresh();
  });
}
/** Check both current images for the configured calibration chessboard. */
async function detect() {
  await task(async () => {
    await checkCorners();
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
    rectify.value = null;
    await refresh();
    ElMessage.success(
      "标定完成。请查看下方结果，并用水平辅助线检查左右画面是否对齐。",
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
    scan.value = await api("/scans", "POST", {
      name: scanName.value,
      near: scanNear.value,
      far: scanFar.value,
    });
    scanCloud.value = null;
    scanFrozen.value = null;
    scanCorners.value = [];
    scanPreview.value = null;
    scanViewId.value = "";
    scanResultError.value = "";
    scanCaptureOpen.value = true;
    scanPhotosOpen.value = true;
    scanCreateOpen.value = false;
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
  scanPreview.value = null;
}
/** Stop scan-local preview polling while preserving the shared camera connection. */
async function stopScanPreview() {
  endPreviewPoll();
}
/** Read a plain image preview; no pose or depth quality gate is used while collecting. */
async function pollScanPreview(id: string, version: number) {
  previewFresh.value = !!scanPreview.value && Date.now() - previewReceivedAt < 2000;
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
  const id = scan.value.id, version = previewVersion;
  status.value = await api("/status");
  if (version !== previewVersion || scan.value?.id !== id || page.value !== 5) return;
  if (!status.value.camera.running) throw new Error("请先在设备连接页连接摄像头，再继续采集。");
  await api(`/scans/${id}/preview/start`, "POST");
  // A page or task change during the request must not leave a hidden preview timer behind.
  if (version !== previewVersion || scan.value?.id !== id || page.value !== 5) return;
  scanCaptureOpen.value = true;
  scanPhotosOpen.value = true;
  scanFrozen.value = null;
  scanCorners.value = [];
  scanSelectionId.value = "";
  freezeLock.value = false;
  scanPreviewActive.value = true;
  previewReceivedAt = 0;
  previewTimer = setInterval(() => pollScanPreview(id, version), 350);
  await pollScanPreview(id, version);
}
/** Open image-only preview, without starting continuous localization. */
async function resumeScan() {
  scanCaptureOpen.value = true;
  scanPhotosOpen.value = true;
  await task(beginScanPreview);
}
/** Hide collection only after local preview polling has stopped; the shared camera stays open. */
async function closeScanCapture() {
  await task(async () => {
    await stopScanPreview();
    scanCaptureOpen.value = false;
  });
}
/** Load a real stored cloud and identify single-view previews separately from fused results. */
async function loadScanCloud(viewId = "") {
  const id = scan.value.id;
  scanResultError.value = "";
  try {
    const result = await api(`/scans/${id}/cloud${viewId ? '?view_id=' + viewId : ''}`);
    if (scan.value?.id !== id) return;
    scanCloud.value = result;
    scanViewId.value = viewId;
    scanModelMode.value = "points";
  } catch (error) {
    scanResultError.value = friendlyError((error as Error).message);
    throw error;
  }
}
/** Switch to a stored cloud without leaving a hidden camera polling loop active. */
async function showScanCloud(viewId = "") {
  await task(async () => {
    await stopScanPreview();
    scanCaptureOpen.value = false;
    await loadScanCloud(viewId);
  });
}
/** Display the observed TSDF mesh without substituting a single-view cloud for fused statistics. */
async function showScanMesh() {
  await task(async () => {
    await stopScanPreview();
    scanCaptureOpen.value = false;
    if (scanViewId.value || !scanCloud.value) await loadScanCloud();
    scanViewId.value = "";
    scanModelMode.value = "mesh";
  });
}
/** Discard only unsaved editor state; saved candidate images are retained. */
function closeScanEditor() {
  scanEditorOpen.value = false;
  scanSelectionId.value = "";
  scanFrozen.value = null;
  scanCorners.value = [];
}
/** Save one original stereo pair immediately; registration is deferred to the batch job. */
async function freezeScan() {
  await task(async () => {
    if (!previewFresh.value) throw new Error("请先开启预览，等画面更新后再拍摄。");
    const result = await api(`/scans/${scan.value.id}/candidates/capture`, "POST");
    scan.value = result.scan;
    scanCloud.value = null;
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
    scanEditorOpen.value = true;
  });
}
/** Save only the selection; weak-depth images remain available for later batch processing. */
async function captureView() {
  await task(async () => {
    if (!scanSelectionId.value || !scanRegion.value) throw new Error("请点击物体区域的两个对角。");
    scan.value = await api(`/scans/${scan.value.id}/candidates/${scanSelectionId.value}`, "PUT", { region: scanRegion.value });
    scanCloud.value = null;
    scanViewId.value = "";
    scanEditorOpen.value = false;
    scanSelectionId.value = "";
    scanFrozen.value = null;
    await refresh();
    ElMessage.success("选框已保存，重新统一处理后生效。");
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
    scanViewId.value = "";
    if (scanSelectionId.value === id) {
      scanEditorOpen.value = false;
      scanSelectionId.value = "";
      scanFrozen.value = null;
      scanCorners.value = [];
    }
    await refresh();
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
  scanViewId.value = "";
  if (scan.value.fused) await loadScanCloud();
  scanPhotosOpen.value = !scan.value.fused;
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
    scanViewId.value = "";
    scanResultError.value = "";
    scanCaptureOpen.value = false;
    const id = scan.value.id;
    let polling = false, finished = false;
    const timer = setInterval(async () => {
      if (polling || page.value !== 5) return;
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
      scanCloud.value = result.scan.fused ? result.cloud : null;
      scanPhotosOpen.value = !result.scan.fused;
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
    scanFrozen.value = null;
    scanCorners.value = [];
    scanCloud.value = null;
    scanCaptureOpen.value = false;
    scanCreateOpen.value = false;
    scanEditorOpen.value = false;
    scanSelectionId.value = "";
    scanViewId.value = "";
    scanResultError.value = "";
    scanPhotosOpen.value = !scan.value.fused;
    if (scan.value.batch?.state === "running") { await monitorScanBatch(id); return; }
    if (scan.value.fused) await loadScanCloud();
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
  if (page.value === 5 && i !== 5) {
    void stopScanPreview().catch(() => {});
    scanCaptureOpen.value = false;
    scanEditorOpen.value = false;
    freezeLock.value = false;
  }
  page.value = i;
  if (i === 6) task(refresh);
  if (i === 5 && scan.value?.batch?.state === "running" && !busy.value)
    void task(() => monitorScanBatch(scan.value.id));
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
        v-for="(id, index) in pageIds"
        :key="id"
        :title="pages[id]"
        :class="{ active: page === id }"
        @click="changePage(id)"
      >
        <span class="nav-num">{{ String(index + 1).padStart(2, "0") }}</span><span
          v-if="!collapsed"
          >{{ pages[id] }}</span
        >
      </button>
    </nav>
  </aside>
  <main
    :class="{ wide: collapsed, 'fixed-workbench': page === 2 || page === 4, 'setup-main': page < 2, 'compact-vision-main': page === 2, 'scan-main': page === 5 }"
    v-loading="busy && !(page === 5 && scan?.batch?.state === 'running')"
    element-loading-text="正在处理真实数据，请稍候…"
  >
    <header>
      <div>
        <span class="eyebrow"
          >BINOCULAR STEREO / {{ String(pageIds.indexOf(page) + 1).padStart(2, "0") }}</span
        >
        <h1>{{ pages[page] }}</h1>
        <p v-if="pageGuides[page]" class="page-intro">{{ pageGuides[page] }}</p>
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
      v-if="!calib && page > 1"
      title="请先在“相机标定”中完成标定或导入文件，之后才能显示实际距离、生成点云。"
      type="warning"
      :closable="false"
      show-icon
    />

    <section v-if="page < 2" class="setup-workspace" :class="{ 'calibration-workspace': page === 1 }">
      <div class="panel setup-controls">
        <div class="setup-row">
          <div class="device-facts">
            <el-tag :type="mode === 'camera' && status.camera.running ? 'success' : 'info'">{{ sourceLabel }}</el-tag>
            <template v-if="mode === 'camera' && page === 0">
              <span>设备 {{ camera.left }}</span><span>左右并排</span>
              <span>{{ status.camera.frame_size?.join(' × ') || `${camera.width} × ${camera.height}` }}</span>
              <span>目标 {{ camera.fps }} FPS</span>
            </template>
            <template v-else-if="mode === 'camera'">
              <span>实时摄像头</span>
              <span v-if="status.camera.frame_size">每目 {{ status.camera.frame_size[0] / 2 }} × {{ status.camera.frame_size[1] }}</span>
            </template>
            <el-select v-else :model-value="pairId" @change="changePair" placeholder="选择已导入图像" class="setup-pair-select">
              <el-option v-for="p in pairs" :key="p.id" :label="p.name" :value="p.id" />
            </el-select>
            <span v-if="page === 1 && mode === 'offline' && selectedPair">{{ selectedPair.width }} × {{ selectedPair.height }}</span>
          </div>
          <div class="setup-actions">
            <template v-if="page === 0">
              <el-button type="primary" :disabled="mode === 'camera' && status.camera.running" @click="cameraAction('start')">{{ mode === 'offline' ? '使用摄像头' : '连接摄像头' }}</el-button>
              <el-button v-if="mode === 'camera'" :disabled="!status.camera.running" @click="cameraAction(status.camera.paused ? 'resume' : 'pause')">{{ status.camera.paused ? '继续采集' : '暂停' }}</el-button>
              <el-button v-if="mode === 'camera'" type="danger" plain :disabled="!status.camera.running" @click="cameraAction('stop')">断开</el-button>
            </template>
            <el-button v-else-if="mode === 'camera' && !inputReady" @click="page = 0">前往设备连接</el-button>
            <el-button @click="openImport(page === 1 ? 'calibration' : 'images')">{{ page === 1 ? '导入标定图像' : '导入图像' }}</el-button>
            <label v-if="page === 1" class="file-button">导入已有参数<input type="file" accept=".json" @change="importCalibration" /></label>
          </div>
        </div>
        <div v-if="page === 1" class="board-fields">
          <label>横向内部角点<NumericInput v-model="board.cols" :min="3" :max="30" help="横向方格数减一。" /></label>
          <label>纵向内部角点<NumericInput v-model="board.rows" :min="3" :max="30" help="纵向方格数减一。" /></label>
          <label>方格边长（米）<NumericInput v-model="board.square_m" :min="0.0001" :max="0.5" :step="0.0005" :precision="4" help="填写实测边长，例如 2.25 厘米为 0.0225 米。" /></label>
          <span class="muted">{{ (board.square_m * 100).toFixed(2) }} cm / 格</span>
        </div>
      </div>
      <div class="image-grid setup-images">
        <ImagePanel :title="page === 1 ? '左目 · 角点检测' : '左目'" :src="(page === 1 && detectResult?.left) || sourceImages.left" />
        <ImagePanel :title="page === 1 ? '右目 · 角点检测' : '右目'" :src="(page === 1 && detectResult?.right) || sourceImages.right" />
      </div>
      <div v-if="page === 1" class="panel setup-row capture-controls">
        <div class="setup-actions">
          <el-checkbox v-if="mode === 'camera'" v-model="autoDetect">自动识别</el-checkbox>
          <el-button :disabled="!inputReady" @click="detect">检查角点</el-button>
          <el-button type="primary" :disabled="!inputReady" @click="collect">{{ mode === 'offline' ? '采集当前图像对' : '拍摄一组' }}</el-button>
          <el-tag v-if="detectResult" :type="detectResult.left_found && detectResult.right_found ? 'success' : 'warning'">左 {{ detectResult.left_found ? '✓' : '未找到' }} / 右 {{ detectResult.right_found ? '✓' : '未找到' }}</el-tag>
        </div>
        <div class="setup-actions">
          <span class="muted">已采集 <strong>{{ samples.length }}</strong> 对 · 建议 15–25 对</span>
          <el-button type="primary" :disabled="samples.length < 6" @click="solve">执行标定</el-button>
        </div>
      </div>
      <section class="panel setup-calibration">
        <div class="setup-row">
          <div class="setup-actions"><h2>{{ page === 0 ? '标定参数' : '标定结果' }}</h2><el-tag :type="calib ? 'success' : 'info'">{{ calib ? '已载入' : '未标定' }}</el-tag>
            <span v-if="page === 0 && calib" class="muted">{{ calib.image_size.join(' × ') }} px · {{ calib.rectified ? '已校正图像参数' : '完整内外参' }}</span>
          </div>
          <div class="setup-actions">
            <label v-if="page === 0" class="file-button">导入标定文件<input type="file" accept=".json" @change="importCalibration" /></label>
            <el-button v-if="page === 0" @click="page = 1">{{ calib ? '查看标定' : '开始标定' }}</el-button>
            <el-button v-if="page === 0 && calib" type="danger" plain @click="clearCalibration">清除标定</el-button>
            <template v-if="page === 1 && calib">
              <el-button :disabled="!inputReady" @click="compareRectification">校正前后对比</el-button>
              <el-button @click="preview = JSON.stringify(calib, null, 2)">详细参数</el-button>
            </template>
          </div>
        </div>
        <div v-if="page === 1 && calib" class="calibration-metrics">
          <div><span>双目拟合误差</span><strong>{{ pixelError(calib.rms) }}</strong></div>
          <div><span>左目拟合误差</span><strong>{{ pixelError(calib.mono_rms?.[0]) }}</strong></div>
          <div><span>右目拟合误差</span><strong>{{ pixelError(calib.mono_rms?.[1]) }}</strong></div>
          <div><span>图像分辨率</span><strong>{{ calib.image_size.join(' × ') }} px</strong></div>
        </div>
        <div v-if="page === 1 && rectify" class="image-grid rectification-images">
          <ImagePanel title="校正前 · 水平辅助线" :src="rectify.before" /><ImagePanel title="校正后 · 水平辅助线" :src="rectify.after" />
        </div>
      </section>
      <details v-if="page === 1" class="panel setup-details">
        <summary>标定样本 · {{ samples.length }} 对</summary>
        <el-table :data="samples" max-height="320" size="small" empty-text="尚未采集标定图像">
          <el-table-column label="样本" width="95"><template #default="{ row, $index }"><span :title="row.id">{{ String($index + 1).padStart(2, '0') }}</span></template></el-table-column>
          <el-table-column label="内部角点" width="110"><template #default="{ row }">{{ row.cols }} × {{ row.rows }}</template></el-table-column>
          <el-table-column label="每组角点拟合误差" min-width="160"><template #header><el-tooltip content="左右目各自单目标定的角点重投影残差，按图像对合并；不等于双目拟合误差。"><span>每组角点拟合误差 ⓘ</span></el-tooltip></template><template #default="{ row }">{{ sampleError(row.id) }}</template></el-table-column>
          <el-table-column label="清晰度（左 / 右）" min-width="150"><template #default="{ row }">{{ row.sharpness?.map((x: number) => x.toFixed(1)).join(' / ') || '—' }}</template></el-table-column>
          <el-table-column label="操作" width="130"><template #default="{ row, $index }">
            <el-button link type="primary" @click="samplePreview = { ...row, number: $index + 1 }">预览</el-button>
            <el-button link type="danger" @click="task(async () => { await api('/calibration/samples/' + row.id, 'DELETE'); await refresh(); })">删除</el-button>
          </template></el-table-column>
        </el-table>
      </details>
      <details class="panel setup-details">
        <summary>{{ page === 0 ? '使用帮助' : '标定帮助' }}</summary>
        <template v-if="page === 0"><p>插好 USB，关闭其他占用摄像头的软件。首次连接请分别遮挡镜头，确认左右顺序，再进行标定。</p><p>默认设备 {{ camera.left }}，每目 {{ camera.width / 2 }} × {{ camera.height }}。更换电脑或 USB 接口后，设备编号可能变化；连接失败时请检查编号。</p><p>导入左右图像后自动断开摄像头；点击“使用摄像头”返回实时输入。图像需同尺寸并按文件名配对。</p></template>
        <template v-else><p>至少 6 对，建议 15–25 对。棋盘格需完整清晰，覆盖不同位置、距离和倾斜方向；方格边长填写实际测量值。</p><p>双目及单目拟合误差是各自标定模型的像素残差，不是实际测距误差。每组误差在样本表中查看；外部参数未提供的误差显示“—”。</p><p>“导入标定图像”检测角点并添加采集样本，之后需执行标定；“导入已有参数”直接载入结果。切换图像来源不会删除原图和样本。</p></template>
      </details>
    </section>

    <section v-if="page === 2" class="workspace-page depth-workspace compact-workspace">
      <div class="vision-toolbar">
        <div class="vision-actions">
          <el-tag type="info">{{ sourceLabel }}</el-tag>
          <template v-if="mode === 'camera' && status.camera.running">
            <el-button v-if="!status.live" type="primary" @click="cameraAction('live')">开启实时处理</el-button>
            <el-button @click="cameraAction(status.camera.paused ? 'resume' : 'pause')">{{ status.camera.paused ? '继续采集' : '暂停采集' }}</el-button>
          </template>
          <el-button v-else-if="mode === 'camera'" type="primary" @click="page = 0">前往设备连接</el-button>
          <el-button v-else type="primary" :disabled="!pairId" @click="processPair">计算离线图像</el-button>
        </div>
        <el-button :disabled="!frame" @click="task(async () => {
          await api('/frames/' + frame!.id + '/save', 'POST');
          await refresh();
          ElMessage.success('已保存左右图像、显示图和原始距离数据');
        })">保存当前结果</el-button>
      </div>
      <div class="depth-layout">
        <div class="depth-visuals">
          <div class="image-grid">
            <ImagePanel title="左目校正图像" :src="frame?.images.left" />
            <ImagePanel title="右目校正图像" :src="frame?.images.right" />
            <ImagePanel title="视差图" hint="单位 px · 灰度" :src="frame?.images.disparity_view" />
            <ImagePanel title="深度图" :hint="frame?.metric ? '单位 m · 算法估计' : '未标定，禁止输出实际距离'" :src="frame?.metric ? frame.images.depth_view : undefined" />
          </div>
          <div class="depth-legend">
            <span>{{ frame?.depth_range[0] ?? settings.min_depth }} m</span><div></div>
            <span>{{ frame?.depth_range[1] ?? settings.max_depth }} m</span><span>黑色：无效 / 超出范围</span>
          </div>
        </div>
        <section class="panel parameter-panel depth-parameters">
          <div class="parameter-scroll">
            <h2>深度计算设置</h2>
            <div class="depth-basic-fields">
              <label>最近显示距离（米）<NumericInput v-model="settings.min_depth" :min="0.01" :step="0.1" help="只保留该距离之后的有效深度。黑色区域没有可用深度。" /></label>
              <label>最远显示距离（米）<NumericInput v-model="settings.max_depth" :min="0.1" :max="1000" :step="0.5" help="只保留该距离之前的有效深度；改变范围也会改变颜色图例。" /></label>
            </div>
            <el-checkbox v-model="settings.wls_enabled">启用 WLS 视差优化</el-checkbox>
            <details class="algorithm-details">
              <summary>高级算法参数</summary>
              <div v-if="settings.wls_enabled" class="algorithm-group">
                <h3>WLS 滤波</h3>
                <label>平滑强度<NumericInput v-model="settings.wls_lambda" :min="100" :max="100000" :step="100" help="越大会更强地传播平滑结果，也可能影响深度边界；需结合三维几何判断。" /></label>
                <label>边缘敏感度<NumericInput v-model="settings.wls_sigma" :min="0.3" :max="3" :step="0.1" :precision="1" help="数值越小越保留弱对比边缘；调大可能跨越不同深度的边界。" /></label>
              </div>
              <div class="algorithm-group">
                <h3>SGBM 立体匹配</h3>
                <label>最小视差<NumericInput v-model="settings.min_disparity" :min="0" :max="256" help="视差搜索起点，单位像素；通常保持 0。" /></label>
                <label>视差搜索范围<NumericInput v-model="settings.num_disparities" :min="16" :max="512" :step="16" step-strictly help="单位像素，必须为 16 的倍数；扩大范围更慢，左侧无效边带也会变宽。" /></label>
                <label>匹配窗口大小<NumericInput v-model="settings.block_size" :min="5" :max="51" :step="2" help="必须为奇数；大窗口更平滑，但可能丢失边缘和小物体细节。" /></label>
                <label>匹配严格程度<NumericInput v-model="settings.uniqueness" :min="0" :max="100" help="越大越严格，错误匹配更少，也可能留下更多无效区域。" /></label>
                <label>小噪点过滤范围<NumericInput v-model="settings.speckle_window" :min="0" :max="1000" :step="10" help="过滤小块孤立匹配；0 表示关闭此项过滤。" /></label>
                <label>噪点判定容差<NumericInput v-model="settings.speckle_range" :min="0" :max="32" help="配合小噪点过滤使用，一般保留默认值。" /></label>
              </div>
            </details>
          </div>
          <div class="parameter-actions depth-actions">
            <el-button type="primary" @click="applySettings">应用并计算</el-button>
            <el-button @click="resetMatchSettings">恢复默认参数</el-button>
          </div>
        </section>
      </div>
      <div class="telemetry depth-telemetry" v-if="frame">
        <span>采集 <strong>{{ frame.source === 'offline' ? '离线图像' : frame.capture_fps == null ? '—' : frame.capture_fps.toFixed(1) + ' FPS' }}</strong></span>
        <span>处理 <strong>{{ frame.processing_fps == null ? '单帧' : frame.processing_fps.toFixed(1) + ' FPS' }}</strong></span>
        <span>有深度估计 <strong>{{ (frame.valid_ratio * 100).toFixed(1) }}%</strong></span>
        <span>独立匹配支持 <strong>{{ frame.quality?.measurement_valid_ratio == null ? '—' : (frame.quality.measurement_valid_ratio * 100).toFixed(1) + '%' }}</strong></span>
        <details class="runtime-details"><summary>详细运行信息</summary><div>
          <span>输入 {{ frame.width }} × {{ frame.height }}</span><span>{{ frame.processing_ms.toFixed(1) }} ms / 帧</span>
          <span>时间差 {{ frame.skew_ms?.toFixed(2) ?? '不适用' }} ms</span><span class="mono">帧 {{ frame.id }}</span>
        </div></details>
      </div>
    </section>

    <section v-if="page === 4" class="workspace-page cloud-workspace">
      <div class="cloud-layout">
        <CloudViewer :cloud="cloud" :size="cloudSize" :mode="cloudMode" :show-all-button="false" :show-source-button="false" :show-center-button="false" :display-limit="cloudRenderLimit" />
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

    <section v-if="page === 5" class="scan-page">
      <div class="panel scan-taskbar">
        <div class="scan-task-title"><h2>{{ scan?.name || '选择扫描任务' }}</h2>
          <el-tag :type="scan?.fused ? 'success' : scan?.batch?.state === 'failed' ? 'danger' : 'info'">{{ scanStateLabel }}</el-tag>
          <span v-if="scan" class="muted">{{ scanStats.total }} 张图像</span>
        </div>
        <div class="scan-task-actions">
          <el-select :model-value="scan?.id" placeholder="恢复历史任务" :disabled="busy" aria-label="恢复历史任务" @change="restoreScan">
            <el-option v-for="saved in scans.filter(item => item.mode === 'moving_camera')" :key="saved.id" :label="saved.name + ' · ' + (saved.candidates?.length ?? saved.views.length) + ' 张'" :value="saved.id" />
          </el-select>
          <el-button type="primary" :disabled="busy" @click="scanCreateOpen = true">新建任务</el-button>
        </div>
      </div>
      <template v-if="scan">
        <div class="scan-review-layout">
          <div class="scan-main-area">
            <section v-if="scanCaptureOpen" class="panel scan-live-panel">
              <div class="scan-section-heading"><h2>照片采集</h2><el-tag :type="previewFresh && scanPreviewActive ? 'success' : 'info'">{{ !status.camera.running ? '摄像头未连接' : scanPreviewActive ? previewFresh ? '实时取景' : '等待新画面' : '预览未开启' }}</el-tag></div>
              <div class="scan-preview-stage">
                <img v-if="scanPreview?.images.left" :src="scanPreview.images.left" alt="扫描实时取景" />
                <div v-else class="scan-preview-empty">{{ status.camera.running ? '开启预览后，停稳再拍摄。' : '请先到设备连接页面连接摄像头。' }}</div>
              </div>
              <div class="scan-capture-actions">
                <el-button v-if="!status.camera.running" type="primary" @click="changePage(0)">前往设备连接</el-button>
                <el-button v-else-if="!scanPreviewActive" :disabled="busy || scan.batch?.state === 'running'" @click="resumeScan">开启预览</el-button>
                <template v-else>
                  <el-button type="primary" :disabled="busy || scan.batch?.state === 'running' || !previewFresh" @click="freezeScan">拍摄并保存候选</el-button>
                  <el-button :disabled="busy" @click="task(stopScanPreview)">停止预览</el-button>
                </template>
                <el-button :disabled="busy" @click="closeScanCapture">返回任务结果</el-button>
              </div>
            </section>
            <section v-else-if="scanCloud" class="panel scan-result-panel">
              <div class="scan-section-heading"><h2>{{ scanViewId ? '单视角点云' : scanModelMode === 'mesh' ? 'TSDF 网格模型' : '融合点云' }}</h2>
                <el-button v-if="scanViewId && scan.fused" link type="primary" :disabled="busy" @click="showScanCloud()">返回融合点云</el-button>
              </div>
              <div class="scan-result-stage"><CloudViewer :cloud="scanModelMode === 'mesh' ? null : scanCloud" :model-url="scanModelMode === 'mesh' && scan.result?.mesh ? '/api/files/' + scan.result.mesh : undefined" :focus-subject="true" :size="scanPointSize" :caption-below="true" mode="rgb" /></div>
            </section>
            <ScanPhotos v-else v-model:open="scanPhotosOpen" :items="scan.candidates || []" :disabled="busy || scan.batch?.state === 'running'" :thumbnail="candidateThumb" @select="editScanCandidate" @cloud="showScanCloud" @remove="removeScanCandidate" />
          </div>
          <aside class="panel scan-summary">
            <h2>任务与结果</h2>
            <dl class="scan-stats"><dt>处理状态</dt><dd>{{ scanStateLabel }}</dd><dt>已采集图像</dt><dd>{{ scanStats.total }} 张</dd><dt>已采用视角</dt><dd>{{ scanStats.accepted }} 张</dd><dt>未采用视角</dt><dd>{{ scanStats.rejected }} 张</dd><dt>融合点云</dt><dd>{{ scanFusionCount == null ? '尚未生成' : scanFusionCount.toLocaleString() + ' 点' }}</dd></dl>
            <details v-if="scan.result" class="scan-help"><summary>算法与运行信息</summary><p>{{ scan.result.algorithm }}</p><p>定位 {{ scan.result.registered_pairs }} 组 · 重投影误差 {{ scan.result.reprojection_error_px?.toFixed(3) }} px</p><p>耗时 {{ scan.result.elapsed_s?.toFixed(1) }} s · 峰值内存 {{ scan.result.peak_rss_mb ?? '—' }} MB</p></details>
            <div v-if="scan.batch" class="scan-progress" aria-live="polite">
              <el-alert :closable="false" :type="scan.batch.state === 'failed' ? 'error' : scan.fused ? 'success' : 'info'" :title="scan.batch.message || scanStateLabel" />
              <el-progress v-if="scan.batch.state === 'running'" :percentage="Math.min(100, Math.round(100 * (scan.batch.done || 0) / Math.max(scan.batch.total || 1, 1)))" />
            </div>
            <el-alert v-if="scanResultError" :title="scanResultError" type="error" :closable="false" />
            <div class="scan-job-actions">
              <el-button type="primary" :disabled="busy || scan.batch?.state === 'running' || !scan.candidates?.length" @click="fuse">{{ scan.fused ? '重新处理并融合' : '统一处理并融合' }}</el-button>
              <el-button v-if="!scanCaptureOpen" :disabled="busy || scan.batch?.state === 'running'" @click="resumeScan">{{ scanStats.total ? '继续采集' : '开始采集' }}</el-button>
              <el-button v-if="scan.fused" :disabled="busy" @click="showScanCloud()">查看融合点云</el-button>
              <el-button v-if="scan.fused && scan.result?.mesh" :disabled="busy" @click="showScanMesh">查看网格模型</el-button>
              <a v-if="scan.fused" class="download" :href="'/api/files/' + (scan.result?.point_cloud || 'scans/' + scan.id + '/fused.ply')">导出融合点云</a>
              <a v-if="scan.fused && scan.result?.mesh" class="download" :href="'/api/files/' + scan.result.mesh">导出网格模型</a>
            </div>
            <label v-if="scanCloud && !scanCaptureOpen && scanModelMode === 'points'" class="scan-point-size">点大小 · {{ scanPointSize.toFixed(1) }}<el-tooltip content="只影响显示，不改变实际点数、几何数据和导出结果。"><span class="scan-inline-help">ⓘ</span></el-tooltip><el-slider v-model="scanPointSize" :min="0.5" :max="6" :step="0.1" /></label>
          </aside>
        </div>
        <ScanPhotos v-if="scanCloud || scanCaptureOpen" v-model:open="scanPhotosOpen" :items="scan.candidates || []" :disabled="busy || scan.batch?.state === 'running'" :thumbnail="candidateThumb" @select="editScanCandidate" @cloud="showScanCloud" @remove="removeScanCandidate" />
      </template>
      <div v-else class="panel scan-no-task">选择历史任务查看照片和结果，或创建新任务开始采集。</div>
      <details class="panel scan-help"><summary>扫描帮助</summary><p>保持物体与背景不动，移动整台双目摄像头；相邻画面尽量保留三分之二重叠，停稳后拍摄。</p><p>先采集相互重叠的图像，再统一处理。查看历史照片、修改选框和重新处理无需连接摄像头。未采用原因显示在图像列表中，原图保留。</p><p>物体选框保存后需重新处理才会更新结果。全部原始左右图像由 COLMAP 固定基线定位并全局优化，再以独立双目深度进行 TSDF 融合；网格只来自有观测支持的体素，不贴照片纹理或强行连接独立视角组。</p></details>
    </section>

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
    <footer v-if="page !== 2 && page !== 4 && page !== 5">
      Binocular Stereo ·
      {{
        frame
          ? `当前数据 ${frame.source === "camera" ? "实时摄像头" : "离线图像"} / 帧 ${frame.id.slice(0, 8)}`
          : "等待真实输入数据"
      }}
    </footer>
  </main>
  <el-dialog v-model="scanCreateOpen" title="创建扫描任务" width="min(620px, 94vw)" destroy-on-close>
    <div class="scan-create-fields">
      <label>任务名称<el-input v-model="scanName" /></label>
      <label>最近距离（米）<NumericInput v-model="scanNear" :min="0.05" :max="100" :step="0.05" help="保留目标并计算扫描视差范围；填写物体可能达到的最近距离。" /></label>
      <label>最远距离（米）<NumericInput v-model="scanFar" :min="0.1" :max="100" :step="0.1" help="设为略大于物体距离，减少远处背景；可对每张图像框选物体。" /></label>
    </div>
    <template #footer><el-button @click="scanCreateOpen = false">取消</el-button><el-button type="primary" :disabled="busy" @click="createScan">创建任务</el-button></template>
  </el-dialog>
  <el-dialog v-model="scanEditorOpen" title="查看图像 / 物体选框" width="min(960px, 94vw)" destroy-on-close @closed="closeScanEditor">
    <div v-if="scanFrozen" class="scan-image-select scan-editor-image" :style="{ maxWidth: `calc(62vh * ${scanFrozen.width / scanFrozen.height})`, margin: '0 auto' }">
      <img :src="scanFrozen.images.left" alt="已保存的扫描图像" @click="selectScanRegion" draggable="false" />
      <div v-if="scanRegion" class="scan-target-box" :style="{ left: scanRegion[0] * 100 + '%', top: scanRegion[1] * 100 + '%', width: (scanRegion[2] - scanRegion[0]) * 100 + '%', height: (scanRegion[3] - scanRegion[1]) * 100 + '%' }"></div>
      <span v-if="scanCorners.length === 1" class="scan-target-mark" :style="{ left: scanCorners[0][0] * 100 + '%', top: scanCorners[0][1] * 100 + '%' }">+</span>
    </div>
    <p class="muted">点击物体区域的两个对角，再保存选框。原始图像保留。</p>
    <template #footer><el-button @click="closeScanEditor">关闭</el-button><el-button type="primary" :disabled="busy || !scanRegion" @click="captureView">保存物体选框</el-button></template>
  </el-dialog>
  <el-dialog v-model="importOpen" destroy-on-close :title="importTarget === 'calibration' ? '导入标定图像' : '导入双目图像'" width="min(720px, 94vw)">
    <p class="muted">左右图像按文件名自然排序配对，原图保留。</p>
    <div class="input-grid">
      <label>左目图像（{{ leftUploads.length }} 张）<input type="file" accept="image/*" multiple @change="leftUploads = fileList($event)" /></label>
      <label>右目图像（{{ rightUploads.length }} 张）<input type="file" accept="image/*" multiple @change="rightUploads = fileList($event)" /></label>
    </div>
    <div class="toolbar"><el-button type="primary" :disabled="busy || !leftUploads.length || leftUploads.length !== rightUploads.length" @click="upload">{{ importTarget === 'calibration' ? '导入并采集角点' : '导入图像' }}</el-button></div>
    <el-alert v-for="reason in importReport" :key="reason" :title="reason" type="warning" :closable="false" />
    <details><summary>已保存图像 / 离线处理</summary>
      <div class="toolbar"><el-select :model-value="pairId" @change="changePair" placeholder="选择已保存图像"><el-option v-for="p in pairs" :key="p.id" :label="p.name" :value="p.id" /></el-select>
        <el-button :disabled="!pairId || busy" @click="processPair">处理当前图像对</el-button><el-button :disabled="!pairs.length || busy" @click="processAllPairs">依次处理并保存全部</el-button>
      </div>
      <el-table v-if="batchResult.length" :data="batchResult" max-height="240" size="small"><el-table-column prop="pair_id" label="图像对" /><el-table-column prop="ok" label="成功" /><el-table-column prop="error" label="失败原因" /><el-table-column prop="folder" label="保存目录" /></el-table>
    </details>
  </el-dialog>
  <el-dialog :model-value="!!samplePreview" :title="'标定样本 ' + String(samplePreview?.number || '').padStart(2, '0')" width="min(1100px, 94vw)" @close="samplePreview = null">
    <div v-if="samplePreview" class="image-grid"><ImagePanel title="左目原图" :src="`/api/files/calibration_samples/${samplePreview.id}/left.png`" /><ImagePanel title="右目原图" :src="`/api/files/calibration_samples/${samplePreview.id}/right.png`" /></div>
  </el-dialog>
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
