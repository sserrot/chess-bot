#!/usr/bin/env node
import crypto from "node:crypto";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

const CF_PAGES_LIMIT_BYTES = 25 * 1024 * 1024; // 25 MiB strict limit

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const FRONTEND_DIR = path.resolve(__dirname, "..");
const REPO_ROOT = path.resolve(FRONTEND_DIR, "..");
const LOCAL_ARTIFACTS_DIR = path.join(REPO_ROOT, "artifacts", "onnx");
const OUT_MODELS_DIR = path.join(FRONTEND_DIR, "public", "models");

function sha256Hex(buf) {
  return crypto.createHash("sha256").update(buf).digest("hex");
}

function assertUnderLimit(label, bytes) {
  if (bytes >= CF_PAGES_LIMIT_BYTES) {
    throw new Error(
      `${label} is ${bytes} bytes (${(bytes / (1024 * 1024)).toFixed(2)} MiB), exceeding Cloudflare Pages 25 MiB limit`
    );
  }
}

async function fetchBuffer(url) {
  const res = await fetch(url);
  if (!res.ok) {
    throw new Error(`HTTP ${res.status} fetching ${url}`);
  }
  return Buffer.from(await res.arrayBuffer());
}

async function main() {
  const baseUrl = (process.env.MODEL_RELEASE_BASE_URL || "").replace(/\/+$/, "");
  fs.mkdirSync(OUT_MODELS_DIR, { recursive: true });

  let manifestBuf;
  if (baseUrl) {
    const manifestUrl = `${baseUrl}/manifest.json`;
    console.log(`Fetching manifest from ${manifestUrl}...`);
    manifestBuf = await fetchBuffer(manifestUrl);
  } else {
    const localManifestPath = path.join(LOCAL_ARTIFACTS_DIR, "manifest.json");
    if (!fs.existsSync(localManifestPath)) {
      throw new Error(
        `Neither MODEL_RELEASE_BASE_URL is set nor local ${localManifestPath} exists. Run pipeline/06_export_onnx.py first.`
      );
    }
    console.log(`Copying local model bundle from ${LOCAL_ARTIFACTS_DIR}...`);
    manifestBuf = fs.readFileSync(localManifestPath);
  }

  const manifest = JSON.parse(manifestBuf.toString("utf-8"));
  const entries = [
    ["model", manifest.model],
    ["thinkTime", manifest.thinkTime],
    ["moves", manifest.moves],
    ["profile", manifest.profile],
  ];

  const expectedFiles = new Set(["manifest.json"]);
  for (const [key, entry] of entries) {
    if (!entry || !entry.file || !entry.sha256) {
      throw new Error(`Invalid manifest entry for ${key}`);
    }
    expectedFiles.add(entry.file);

    const destPath = path.join(OUT_MODELS_DIR, entry.file);
    let buf;
    if (fs.existsSync(destPath)) {
      const existing = fs.readFileSync(destPath);
      if (sha256Hex(existing) === entry.sha256) {
        buf = existing;
      }
    }

    if (!buf) {
      if (baseUrl) {
        const url = `${baseUrl}/${entry.file}`;
        console.log(`Downloading ${key}: ${url}...`);
        buf = await fetchBuffer(url);
      } else {
        const srcPath = path.join(LOCAL_ARTIFACTS_DIR, entry.file);
        buf = fs.readFileSync(srcPath);
      }
      const actualSha = sha256Hex(buf);
      if (actualSha !== entry.sha256) {
        throw new Error(
          `SHA-256 mismatch for ${entry.file}: expected ${entry.sha256}, got ${actualSha}`
        );
      }
      fs.writeFileSync(destPath, buf);
    }

    assertUnderLimit(entry.file, buf.byteLength);
    console.log(
      `  [OK] ${key}: ${entry.file} (${(buf.byteLength / (1024 * 1024)).toFixed(2)} MiB, sha256=${entry.sha256.slice(0, 12)}...)`
    );
  }

  fs.writeFileSync(path.join(OUT_MODELS_DIR, "manifest.json"), manifestBuf);

  // Remove stale files from public/models/
  for (const fname of fs.readdirSync(OUT_MODELS_DIR)) {
    if (!expectedFiles.has(fname)) {
      fs.rmSync(path.join(OUT_MODELS_DIR, fname));
    }
  }
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
