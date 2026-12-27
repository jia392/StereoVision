<script setup lang="ts">
// Display a titled image with a consistent placeholder before capture is available.
defineProps<{ title: string; src?: string; hint?: string }>();
</script>
<template>
  <section class="image-panel">
    <div class="image-title">
      {{ title }}<span>{{ hint }}</span>
    </div>
    <div class="image-body">
      <img v-if="src" :src="src" :alt="title" />
      <div v-else class="empty-image">尚无图像 · 请连接设备或导入双目图像</div>
    </div>
  </section>
</template>
