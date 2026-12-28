<script setup lang="ts">
import { onMounted, onBeforeUnmount, ref, watch } from "vue";
import * as THREE from "three";
import { OrbitControls } from "three/examples/jsm/controls/OrbitControls.js";
import { PLYLoader } from "three/examples/jsm/loaders/PLYLoader.js";
import { OBJLoader } from "three/examples/jsm/loaders/OBJLoader.js";
import { mergeGeometries } from "three/examples/jsm/utils/BufferGeometryUtils.js";
import type { Cloud } from "../api";
// Inputs contain backend geometry; camera controls change only its presentation.
const props = withDefaults(defineProps<{
  cloud: Cloud | null;
  size: number;
  mode: string;
  modelUrl?: string;
  focusSubject?: boolean;
  showAllButton?: boolean;
  showCenterButton?: boolean;
  displayLimit?: number;
}>(), { showCenterButton: true });
const host = ref<HTMLDivElement>();
// Keep WebGL resources outside Vue reactivity and dispose them when replacing the display.
let renderer: THREE.WebGLRenderer,
  scene: THREE.Scene,
  camera: THREE.PerspectiveCamera,
  controls: OrbitControls,
  points: THREE.Points | THREE.Mesh | undefined,
  observer: ResizeObserver,
  raf = 0,
  loadVersion = 0;
const issue = ref("");
const modelInfo = ref("");
const sourceViewActive = ref(false);
const centeredAtSource = ref(false);
const renderedCount = ref(0);
const renderFps = ref(0);
/** Release model textures as well as geometry when switching back to a point cloud. */
function disposeObject(object: THREE.Points | THREE.Mesh) {
  object.geometry.dispose();
  const material = object.material as THREE.Material & { map?: THREE.Texture };
  material.map?.dispose();
  material.dispose();
}
/** Flush pending orbit motion before restoring a precise viewing camera. */
function clearDamping() {
  const enabled = controls.enableDamping;
  controls.enableDamping = false;
  controls.update();
  controls.enableDamping = enabled;
}
/** Adjust preview sprites for canvas scale and subsampled point density. */
function pointSize() {
  const input = props.cloud?.source_camera;
  if (!input || !host.value || !props.cloud?.displayed) return props.size;
  const scale = Math.min(
    host.value.clientWidth / input.width,
    host.value.clientHeight / input.height,
  );
  if (props.displayLimit !== undefined) {
    // Point spacing grows with the square root of density, not with the discarded point count.
    const density = Math.min(2, Math.sqrt(props.cloud!.displayed / Math.max(renderedCount.value, 1)));
    return THREE.MathUtils.clamp(props.size * scale * density, 0.5, 12);
  }
  // Account for real point density on screen; larger sprites do not create or export new geometry.
  const footprint = Math.min(
    6,
    Math.max(2, (scale * props.cloud.count) / props.cloud.displayed),
  );
  return (props.size * footprint) / 2;
}
/** Change only the GPU draw range; stable shuffled input makes every prefix an irregular sample. */
function updateDrawRange() {
  if (!(points instanceof THREE.Points)) return;
  const total = points.geometry.getAttribute("position").count;
  renderedCount.value = props.displayLimit === undefined
    ? total : Math.min(total, Math.max(0, Math.round(props.displayLimit)));
  points.geometry.setDrawRange(0, renderedCount.value);
  updatePointSize();
}
/** Refresh point material size without changing cloud geometry. */
function updatePointSize() {
  if (points instanceof THREE.Points)
    (points.material as THREE.PointsMaterial).size = pointSize();
}
/** Reproduce calibrated camera intrinsics inside the available viewport. */
function applySourceProjection() {
  const input = props.cloud?.source_camera;
  if (!input || !host.value) return;
  const width = host.value.clientWidth,
    height = host.value.clientHeight;
  if (!width || !height) return;
  // Letterbox the original pinhole camera inside the canvas, including its principal-point offset.
  const scale = Math.min(width / input.width, height / input.height);
  const fx = input.fx * scale,
    fy = input.fy * scale;
  const cx = width / 2 + (input.cx - input.width / 2) * scale;
  const cy = height / 2 + (input.cy - input.height / 2) * scale;
  camera.fov = THREE.MathUtils.radToDeg(2 * Math.atan(height / (2 * fy)));
  const near = camera.near;
  camera.projectionMatrix.makePerspective(
    (-cx * near) / fx,
    ((width - cx) * near) / fx,
    (cy * near) / fy,
    (-(height - cy) * near) / fy,
    near,
    camera.far,
  );
  camera.projectionMatrixInverse.copy(camera.projectionMatrix).invert();
}
/** Restore the capture origin and original calibrated camera projection. */
function sourceView() {
  if (!props.cloud?.source_camera || !points || !camera) return;
  const position = points.geometry.getAttribute("position");
  const depths: number[] = [];
  for (let i = 0; i < position.count; i++) {
    const z = position.getZ(i);
    if (z > 0) depths.push(z);
  }
  depths.sort((a, b) => a - b);
  clearDamping();
  centeredAtSource.value = false;
  camera.position.set(0, 0, 0);
  camera.up.set(0, -1, 0);
  controls.target.set(
    0,
    0,
    Math.max(depths[Math.floor(depths.length / 2)] || 1, 0.05),
  );
  camera.near = 0.00001;
  camera.far = Math.max(10, (depths[depths.length - 1] || 1) * 1.2);
  camera.lookAt(controls.target);
  controls.update();
  sourceViewActive.value = true;
  applySourceProjection();
}
/** Center angular coverage or fit all points without modifying their coordinates. */
function reset(showAll = false) {
  if (!points) return;
  sourceViewActive.value = false;
  centeredAtSource.value = false;
  clearDamping();
  camera.fov = 55;
  if (
    !showAll &&
    props.cloud?.source_camera && !props.focusSubject &&
    points instanceof THREE.Points
  ) {
    // Center angular coverage from the capture origin instead of moving into an uncertain surface.
    const position = points.geometry.getAttribute("position");
    const raysX: number[] = [],
      raysY: number[] = [],
      depths: number[] = [];
    const stride = Math.max(1, Math.ceil(position.count / 20000));
    for (let i = 0; i < position.count; i += stride) {
      const z = position.getZ(i);
      if (z > 0) {
        raysX.push(position.getX(i) / z);
        raysY.push(position.getY(i) / z);
        depths.push(z);
      }
    }
    if (depths.length) {
      [raysX, raysY, depths].forEach((values) => values.sort((a, b) => a - b));
      const median = (values: number[]) =>
        values[Math.floor(values.length / 2)];
      const z = median(depths);
      camera.position.set(0, 0, 0);
      controls.target.set(median(raysX) * z, median(raysY) * z, z);
      camera.lookAt(controls.target);
      camera.updateMatrixWorld(true);
      const x: number[] = [],
        y: number[] = [];
      const point = new THREE.Vector3();
      for (let i = 0; i < position.count; i += stride) {
        point
          .fromBufferAttribute(position, i)
          .applyMatrix4(camera.matrixWorldInverse);
        if (point.z < 0) {
          x.push(Math.abs(point.x / point.z));
          y.push(Math.abs(point.y / point.z));
        }
      }
      x.sort((a, b) => a - b);
      y.sort((a, b) => a - b);
      const extent = Math.max(
        y[Math.floor(y.length * 0.97)] || 0.2,
        (x[Math.floor(x.length * 0.97)] || 0.2) / camera.aspect,
      );
      camera.fov = THREE.MathUtils.clamp(
        THREE.MathUtils.radToDeg(2 * Math.atan(extent * 1.08)),
        10,
        110,
      );
      camera.near = 0.00001;
      camera.far = Math.max(10, depths[depths.length - 1] * 1.2);
      camera.updateProjectionMatrix();
      controls.update();
      centeredAtSource.value = true;
      return;
    }
  }
  const geometry = points.geometry;
  geometry.computeBoundingBox();
  geometry.computeBoundingSphere();
  const bounds = geometry.boundingBox!.clone();
  if (!showAll && props.focusSubject && points instanceof THREE.Points) {
    bounds.copy(subjectBounds(geometry));
  } else if (!showAll && points instanceof THREE.Points) {
    // Robust framing changes only the camera, never the rendered/exported points.
    const position = geometry.getAttribute("position");
    const axes = [[], [], []] as number[][];
    const step = Math.max(1, Math.ceil(position.count / 20000));
    for (let i = 0; i < position.count; i += step) {
      axes[0].push(position.getX(i));
      axes[1].push(position.getY(i));
      axes[2].push(position.getZ(i));
    }
    axes.forEach((values) => values.sort((a, b) => a - b));
    if (axes[0].length) {
      bounds.min.set(
        ...(axes.map(
          (values) => values[Math.floor((values.length - 1) * 0.03)],
        ) as [number, number, number]),
      );
      bounds.max.set(
        ...(axes.map(
          (values) => values[Math.ceil((values.length - 1) * 0.97)],
        ) as [number, number, number]),
      );
    }
  }
  const center = bounds.getCenter(new THREE.Vector3());
  const size = bounds.getSize(new THREE.Vector3());
  const tanVertical = Math.tan(THREE.MathUtils.degToRad(camera.fov / 2));
  const distance =
    Math.max(
      size.y / (2 * tanVertical),
      size.x / (2 * tanVertical * camera.aspect),
      0.03,
    ) *
      1.2 +
    size.z / 2;
  controls.target.copy(center);
  camera.position.copy(center).add(new THREE.Vector3(0, 0, -distance));
  const radius = Math.max(geometry.boundingSphere!.radius, 0.01);
  camera.near = Math.max(distance / 10000, 0.00001);
  camera.far = Math.max(
    distance + radius * 4 + center.distanceTo(geometry.boundingSphere!.center),
    100,
  );
  camera.updateProjectionMatrix();
  controls.update();
}
/** Frame the largest spatial group for scans while keeping every point visible and exportable. */
function subjectBounds(geometry: THREE.BufferGeometry) {
  const position = geometry.getAttribute("position");
  const axes = [[], [], []] as number[][];
  for (let i = 0; i < position.count; i++) {
    axes[0].push(position.getX(i));
    axes[1].push(position.getY(i));
    axes[2].push(position.getZ(i));
  }
  axes.forEach((values) => values.sort((a, b) => a - b));
  // Use a scale-aware grid to separate nearby object surfaces from distant background groups.
  const span = Math.max(...axes.map((values) =>
    values[Math.floor((values.length - 1) * 0.95)] -
    values[Math.floor((values.length - 1) * 0.05)],
  ));
  const cellSize = Math.max(0.005, span / 24);
  const cells = new Map<string, { xyz: number[]; indices: number[] }>();
  for (let i = 0; i < position.count; i++) {
    const xyz = [position.getX(i), position.getY(i), position.getZ(i)]
      .map((value) => Math.floor(value / cellSize));
    const key = xyz.join(",");
    if (!cells.has(key)) cells.set(key, { xyz, indices: [] });
    cells.get(key)!.indices.push(i);
  }
  const remaining = new Set(cells.keys());
  let largest: number[] = [];
  while (remaining.size) {
    const seed = remaining.values().next().value!;
    remaining.delete(seed);
    const pending = [seed], group: number[] = [];
    while (pending.length) {
      const cell = cells.get(pending.pop()!)!;
      group.push(...cell.indices);
      for (let dx = -1; dx <= 1; dx++)
        for (let dy = -1; dy <= 1; dy++)
          for (let dz = -1; dz <= 1; dz++) {
            const key = [cell.xyz[0] + dx, cell.xyz[1] + dy, cell.xyz[2] + dz].join(",");
            if (remaining.delete(key)) pending.push(key);
          }
    }
    if (group.length > largest.length) largest = group;
  }
  const bounds = new THREE.Box3();
  const point = new THREE.Vector3();
  for (const index of largest) bounds.expandByPoint(point.fromBufferAttribute(position, index));
  return bounds.isEmpty() ? geometry.boundingBox!.clone() : bounds;
}
/** Replace the displayed cloud and dispose of the previous graphics resources. */
function draw(fit = true) {
  if (!scene) return;
  // Invalidate pending PLY requests before replacing the current display.
  loadVersion++;
  issue.value = "";
  modelInfo.value = "";
  renderedCount.value = 0;
  if (points) {
    scene.remove(points);
    disposeObject(points);
    points = undefined;
  }
  if (props.modelUrl) {
    loadModel(props.modelUrl, loadVersion);
    return;
  }
  const c = props.cloud;
  if (!c || !(c.packed ? c.displayed : c.points.length)) return;
  // Upload XYZ directly; viewing transforms are never baked into the supplied geometry.
  const count = c.packed ? c.displayed : c.points.length;
  const position = c.packed
    ? new THREE.InterleavedBufferAttribute(new THREE.InterleavedBuffer(c.packed, 6), 3, 0)
    : new THREE.BufferAttribute(new Float32Array(c.points.flat()), 3);
  const colors = new Float32Array(count * 3);
  let min = Infinity,
    max = -Infinity;
  for (let i = 0; i < count; i++) {
    const z = position.getZ(i);
    min = Math.min(min, z);
    max = Math.max(max, z);
  }
  // RGB reproduces image colors; the alternate palette visualizes relative forward depth.
  const temporary = new THREE.Color();
  for (let i = 0; i < count; i++) {
    const r = c.packed ? c.packed[i * 6 + 3] : c.colors[i][0];
    const green = c.packed ? c.packed[i * 6 + 4] : c.colors[i][1];
    const b = c.packed ? c.packed[i * 6 + 5] : c.colors[i][2];
    const color =
      props.mode === "rgb"
        ? temporary.setRGB(r, green, b, THREE.SRGBColorSpace)
        : temporary.setHSL(
            0.66 * (1 - (position.getZ(i) - min) / (max - min || 1)),
            0.85,
            0.55,
          );
    colors.set([color.r, color.g, color.b], i * 3);
  }
  const g = new THREE.BufferGeometry();
  g.setAttribute("position", position);
  g.setAttribute("color", new THREE.BufferAttribute(colors, 3));
  points = new THREE.Points(
    g,
    new THREE.PointsMaterial({
      size: pointSize(),
      vertexColors: true,
      sizeAttenuation: false,
    }),
  );
  scene.add(points);
  updateDrawRange();
  if (fit) {
    if (c.source_camera && !props.focusSubject) sourceView();
    else reset();
  }
}
/** Load a PLY model and ignore stale responses after the selection changes. */
async function loadModel(url: string, version: number) {
  try {
    if (url.split("?")[0].endsWith(".obj")) {
      await loadTexturedModel(url, version);
      return;
    }
    const r = await fetch(url);
    if (!r.ok) throw new Error("无法读取 PLY 文件");
    const data = await r.arrayBuffer();
    // A newer selection may have completed while this network request was in flight.
    if (version !== loadVersion) return;
    const g = new PLYLoader().parse(data);
    const colored = !!g.getAttribute("color");
    if (g.index) {
      g.computeVertexNormals();
      points = new THREE.Mesh(
        g,
        new THREE.MeshStandardMaterial({
          color: colored ? 0xffffff : 0x8bb9e8,
          vertexColors: colored,
          side: THREE.DoubleSide,
          roughness: 0.8,
        }),
      );
      modelInfo.value = `网格 · ${g.getAttribute("position").count.toLocaleString()} 个顶点 · ${(g.index.count / 3).toLocaleString()} 个三角形`;
    } else {
      points = new THREE.Points(
        g,
        new THREE.PointsMaterial({
          color: colored ? 0xffffff : 0x8bb9e8,
          vertexColors: colored,
          size: pointSize(),
          sizeAttenuation: false,
        }),
      );
      modelInfo.value = `PLY · ${g.getAttribute("position").count.toLocaleString()} 个点`;
    }
    scene.add(points);
    reset();
  } catch (e) {
    issue.value = (e as Error).message;
  }
}
/** Display an OBJ with its photo atlas; the existing PLY and single-frame paths remain separate. */
async function loadTexturedModel(url: string, version: number) {
  const response = await fetch(url);
  if (!response.ok) throw new Error("无法读取纹理模型");
  const object = new OBJLoader().parse(await response.text());
  const geometries: THREE.BufferGeometry[] = [];
  object.traverse(child => {
    if (child instanceof THREE.Mesh) geometries.push(child.geometry);
  });
  if (!geometries.length) throw new Error("模型没有可显示的三角面");
  const geometry = geometries.length === 1 ? geometries[0] : mergeGeometries(geometries);
  if (!geometry) throw new Error("无法组合模型表面");
  const textureUrl = url.replace(/\.obj(?=\?|$)/, "_0.png");
  let texture: THREE.Texture;
  try { texture = await new THREE.TextureLoader().loadAsync(textureUrl); }
  catch { geometry.dispose(); throw new Error("无法读取照片纹理，请重新生成模型"); }
  if (version !== loadVersion) { geometry.dispose(); texture.dispose(); return; }
  texture.colorSpace = THREE.SRGBColorSpace;
  texture.anisotropy = Math.min(8, renderer.capabilities.getMaxAnisotropy());
  points = new THREE.Mesh(geometry, new THREE.MeshBasicMaterial({ map: texture, side: THREE.DoubleSide }));
  modelInfo.value = `照片纹理网格 · ${(geometry.getAttribute("position").count / 3).toLocaleString()} 个三角形`;
  scene.add(points);
  reset();
}
// Geometry changes redraw the object; color changes retain the current viewing position.
watch(
  () => props.cloud,
  () => draw(),
);
watch(
  () => props.modelUrl,
  () => draw(),
);
watch(
  () => props.mode,
  () => draw(false),
);
watch(() => props.size, updatePointSize);
watch(() => props.displayLimit, updateDrawRange);
// Initialize once, then adapt projection and sprite size to canvas resizing.
onMounted(() => {
  try {
    scene = new THREE.Scene();
    scene.background = new THREE.Color("#111d2c");
    scene.add(new THREE.HemisphereLight(0xffffff, 0x45556a, 3));
    const light = new THREE.DirectionalLight(0xffffff, 2);
    light.position.set(-1, -2, -3);
    scene.add(light);
    renderer = new THREE.WebGLRenderer({ antialias: true });
    renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
    host.value!.appendChild(renderer.domElement);
    camera = new THREE.PerspectiveCamera(55, 1, 0.001, 1000);
    camera.up.set(0, -1, 0);
    controls = new OrbitControls(camera, renderer.domElement);
    controls.enableDamping = true;
    controls.addEventListener("start", () => {
      centeredAtSource.value = false;
    });
    observer = new ResizeObserver(() => {
      const w = host.value!.clientWidth,
        h = host.value!.clientHeight;
      renderer.setSize(w, h);
      updatePointSize();
      camera.aspect = w / h;
      if (sourceViewActive.value) applySourceProjection();
      else camera.updateProjectionMatrix();
    });
    observer.observe(host.value!);
    // Animate orbit damping even when no new camera frame or geometry has arrived.
    let measuredFrames = 0, measuredSince = performance.now();
    const loop = () => {
      raf = requestAnimationFrame(loop);
      controls.update();
      renderer.render(scene, camera);
      if (props.displayLimit !== undefined) {
        measuredFrames++;
        const now = performance.now();
        if (now - measuredSince >= 1000) {
          renderFps.value = Math.round(measuredFrames * 1000 / (now - measuredSince));
          measuredFrames = 0;
          measuredSince = now;
        }
      }
    };
    loop();
    draw();
  } catch (e) {
    issue.value = String(e);
  }
});
// Stop animation and release GPU buffers, materials, observers, and event handlers.
onBeforeUnmount(() => {
  loadVersion++;
  cancelAnimationFrame(raf);
  observer?.disconnect();
  controls?.dispose();
  if (points) {
    disposeObject(points);
  }
  renderer?.dispose();
});
</script>
<template>
  <div class="cloud-wrap">
    <div ref="host" class="cloud-canvas"></div>
    <div class="cloud-caption" :class="{ 'cloud-caption--density': displayLimit !== undefined }">
      {{
        modelUrl
          ? modelInfo || "正在读取 PLY…"
          : cloud
            ? `${cloud.count.toLocaleString()} 个点 · 当前显示 ${renderedCount.toLocaleString()} 点${displayLimit !== undefined ? ' · ' + renderFps + ' FPS' : ''}`
            : "尚未生成点云"
      }}<br />{{
        sourceViewActive
          ? "按原相机内参显示；拖动可观察三维结构。"
          : centeredAtSource
            ? "从拍摄位置居中查看，不自动识别物体；缺失深度仍为空。"
            : "已调整三维观察位置；几何与导出数据未改变。"
      }}<br />左键拖动旋转 · 右键拖动平移 · 滚轮缩放 · 长度单位：米
    </div>
    <div class="reset-view viewer-actions">
      <el-button v-if="cloud?.source_camera && !modelUrl" @click="sourceView"
        >相机原视角</el-button
      ><el-button v-if="showCenterButton !== false" @click="reset()">{{ focusSubject ? '聚焦主体' : '居中查看' }}</el-button
      ><el-button v-if="showAllButton !== false" @click="reset(true)">查看全部点</el-button>
    </div>
    <div v-if="issue" class="viewer-error">{{ issue }}</div>
  </div>
</template>
<style scoped>
.cloud-caption--density {
  background: rgba(17, 29, 44, 0.78);
  padding: 8px 12px;
  border-radius: 8px;
  max-width: calc(100% - 40px);
}
</style>
