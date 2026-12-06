import fs from "node:fs";
import path from "node:path";
import { defineConfig, type Plugin } from "vite";
import react from "@vitejs/plugin-react";

const ORT_FILES = [
  "ort-wasm-simd-threaded.wasm",
  "ort-wasm-simd-threaded.mjs",
];

function localRuntimeAssetsPlugin(): Plugin {
  return {
    name: "local-runtime-assets-plugin",
    buildStart() {
      const ortSrcDir = path.resolve(__dirname, "node_modules/onnxruntime-web/dist");
      const ortDstDir = path.resolve(__dirname, "public/ort");
      fs.mkdirSync(ortDstDir, { recursive: true });
      for (const file of ORT_FILES) {
        const src = path.join(ortSrcDir, file);
        const dst = path.join(ortDstDir, file);
        if (fs.existsSync(src)) {
          fs.copyFileSync(src, dst);
        }
      }

      // Ensure local dev also has public/models populated from ../artifacts/onnx if present
      const localModelsSrc = path.resolve(__dirname, "../artifacts/onnx");
      const modelsDst = path.resolve(__dirname, "public/models");
      const localManifest = path.join(localModelsSrc, "manifest.json");
      if (fs.existsSync(localManifest) && !fs.existsSync(path.join(modelsDst, "manifest.json"))) {
        fs.mkdirSync(modelsDst, { recursive: true });
        for (const entry of fs.readdirSync(localModelsSrc)) {
          const srcFile = path.join(localModelsSrc, entry);
          if (fs.statSync(srcFile).isFile()) {
            fs.copyFileSync(srcFile, path.join(modelsDst, entry));
          }
        }
      }
    },
    configureServer(server) {
      // Allow onnxruntime-web dynamic import("/ort/*.mjs?import") in Vite dev mode
      server.middlewares.use((req, res, next) => {
        if (req.url && req.url.startsWith("/ort/") && req.url.includes(".mjs")) {
          const cleanName = req.url.split("?")[0].replace(/^\/ort\//, "");
          if (ORT_FILES.includes(cleanName)) {
            const filePath = path.resolve(__dirname, "public/ort", cleanName);
            if (fs.existsSync(filePath)) {
              res.setHeader("Content-Type", "application/javascript; charset=utf-8");
              fs.createReadStream(filePath).pipe(res);
              return;
            }
          }
        }
        next();
      });
    },
  };
}

export default defineConfig({
  plugins: [react(), localRuntimeAssetsPlugin()],
  optimizeDeps: {
    exclude: ["onnxruntime-web"],
  },
  server: {
    port: 5173,
  },
});
