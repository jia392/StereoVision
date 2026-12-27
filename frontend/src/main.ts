import { createApp } from "vue";
import ElementPlus from "element-plus";
import "element-plus/dist/index.css";
import "./style.css";
import App from "./App.vue";
// Register shared UI controls and mount the stereo workbench.
createApp(App).use(ElementPlus).mount("#app");
