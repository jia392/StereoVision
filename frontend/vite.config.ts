import { defineConfig } from "vite";
import vue from "@vitejs/plugin-vue";
export default defineConfig({
  plugins: [vue()],
  // During development, route API and socket requests to the local Python service.
  server: {
    proxy: {
      "/api": "http://127.0.0.1:8000",
      "/ws": { target: "ws://127.0.0.1:8000", ws: true },
    },
  },
  // Keep large shared libraries in separate production chunks for browser caching.
  build: {
    rollupOptions: {
      output: {
        manualChunks: { three: ["three"], ui: ["element-plus"], vue: ["vue"] },
      },
    },
  },
});
