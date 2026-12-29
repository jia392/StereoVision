<script setup lang="ts">
// Display stored candidate metadata; processing and persistence remain owned by the parent.
defineProps<{
  items: any[];
  open: boolean;
  disabled: boolean;
  thumbnail: (candidate: any) => string;
}>();
const emit = defineEmits<{
  "update:open": [value: boolean];
  select: [id: string];
  cloud: [viewId: string];
  remove: [id: string];
}>();
const labels: Record<string, string> = {
  draft: "待选框", pending: "待处理", processing: "处理中", accepted: "已采用", rejected: "未采用",
};
</script>

<template>
  <details class="scan-photos panel" :open="open" @toggle="emit('update:open', ($event.target as HTMLDetailsElement).open)">
    <summary>已采集图像 · {{ items.length }} 张</summary>
    <el-table :data="items" max-height="360" size="small" empty-text="尚未采集图片。">
      <el-table-column type="expand" width="35">
        <template #default="{ row }">
          <div class="candidate-details">
            <p v-if="row.reason">{{ row.reason }}</p>
            <dl v-if="row.quality">
              <dt>{{ row.quality.sfm_observations != null ? 'SfM 三维观测数' : '独立深度定位点' }}</dt><dd>{{ row.quality.sfm_observations ?? row.quality.reliable_features ?? '—' }}</dd>
              <template v-if="row.quality.reprojection_median_px != null"><dt>重投影误差中位值</dt><dd>{{ row.quality.reprojection_median_px.toFixed(3) }} px</dd></template>
              <dt>跨视角确认点</dt><dd>{{ row.quality.confirmed_points ?? '—' }}</dd>
              <dt>输入几何点</dt><dd>{{ row.quality.input_points ?? row.quality.object_points ?? '—' }}</dd>
              <dt>可靠深度比例</dt><dd>{{ row.quality.reliable_depth_ratio == null ? '—' : (row.quality.reliable_depth_ratio * 100).toFixed(1) + '%' }}</dd>
            </dl>
          </div>
        </template>
      </el-table-column>
      <el-table-column label="图像" width="105">
        <template #default="{ row, $index }">
          <button class="candidate-image" :disabled="disabled" :title="'查看图片 ' + ($index + 1)" @click="emit('select', row.id)">
            <img :src="thumbnail(row)" :alt="'图片 ' + ($index + 1)" />
            <span>{{ String($index + 1).padStart(2, '0') }}</span>
          </button>
        </template>
      </el-table-column>
      <el-table-column label="状态" width="95">
        <template #default="{ row }"><el-tag :type="row.status === 'accepted' ? 'success' : row.status === 'rejected' ? 'warning' : 'info'">{{ labels[row.status] || row.status }}</el-tag></template>
      </el-table-column>
      <el-table-column label="处理说明 / 未采用原因" min-width="180">
        <template #default="{ row }">{{ row.status === 'accepted' ? '已通过筛选' : row.reason || '等待统一处理' }}</template>
      </el-table-column>
      <el-table-column label="操作" width="190">
        <template #default="{ row }">
          <el-button link type="primary" :disabled="disabled" @click="emit('select', row.id)">查看 / 选框</el-button>
          <el-button v-if="row.status === 'accepted' && row.view_id" link type="primary" :disabled="disabled" @click="emit('cloud', row.view_id)">点云</el-button>
          <el-button link type="danger" :disabled="disabled" @click="emit('remove', row.id)">移除</el-button>
        </template>
      </el-table-column>
    </el-table>
  </details>
</template>

<style scoped>
summary { cursor: pointer; color: #48617e; font-size: 14px; }
details[open] > summary { margin-bottom: 12px; }
.candidate-image { position: relative; padding: 0; border: 0; background: transparent; display: block; }
.candidate-image img { width: 74px; height: 50px; object-fit: contain; background: #e9edf3; border-radius: 4px; display: block; }
.candidate-image span { position: absolute; bottom: 1px; left: 2px; background: #20344cd9; color: white; border-radius: 3px; font-size: 11px; padding: 0 4px; }
.candidate-details { padding: 4px 16px 8px; color: #60738b; font-size: 12px; }
.candidate-details p { margin: 4px 0 10px; }
.candidate-details dl { display: grid; grid-template-columns: 120px 1fr; gap: 6px; margin: 0; }
.candidate-details dd { margin: 0; }
</style>
