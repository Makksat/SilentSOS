import { defineConfig } from "vite";
import { localOllamaPlugin } from "./viteOllamaPlugin.ts";

export default defineConfig({
  plugins: [localOllamaPlugin()],
  server: {
    host: "127.0.0.1",
  },
});
