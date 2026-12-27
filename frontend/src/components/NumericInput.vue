<script setup lang="ts">
import { useAttrs } from "vue";

// Forward the original value, constraints, and change events without altering input semantics.
defineOptions({ inheritAttrs: false });
defineProps<{ help?: string }>();
// Forward model bindings and numeric constraints to the original Element Plus input unchanged.
const attrs = useAttrs();
</script>

<template>
  <div class="numeric-field">
    <el-input-number v-bind="attrs">
      <template #decrease-icon><span class="step-symbol">−</span></template>
      <template #increase-icon><span class="step-symbol">+</span></template>
    </el-input-number>
    <el-tooltip v-if="help" :content="help" placement="top" :show-after="150">
      <button type="button" class="field-help" :aria-label="help">?</button>
    </el-tooltip>
  </div>
</template>
