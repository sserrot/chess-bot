import type {
  InitProgress,
  ModelInfo,
  MoveRequest,
  MoveResponse,
  PlayerProfile,
} from "./types";

export interface EngineClient {
  init(onProgress?: (progress: InitProgress) => void): Promise<PlayerProfile>;
  getProfile(): Promise<PlayerProfile>;
  getModelInfo(): ModelInfo | null;
  requestMove(req: MoveRequest, signal?: AbortSignal): Promise<MoveResponse>;
}

export class BrowserEngineClient implements EngineClient {
  private worker: Worker | null = null;
  private initPromise: Promise<PlayerProfile> | null = null;
  private profile: PlayerProfile | null = null;
  private modelInfo: ModelInfo | null = null;
  private progressListeners = new Set<(progress: InitProgress) => void>();
  private nextId = 1;
  private pending = new Map<
    number,
    { resolve: (res: MoveResponse) => void; reject: (err: Error) => void }
  >();

  init(onProgress?: (progress: InitProgress) => void): Promise<PlayerProfile> {
    if (onProgress) {
      this.progressListeners.add(onProgress);
    }
    if (this.profile) {
      onProgress?.({
        phase: "ready",
        loadedBytes: 1,
        totalBytes: 1,
        message: "Ready",
      });
      return Promise.resolve(this.profile);
    }
    if (this.initPromise) {
      return this.initPromise;
    }

    this.initPromise = new Promise<PlayerProfile>((resolve, reject) => {
      const worker = new Worker(new URL("./engine.worker.ts", import.meta.url), {
        type: "module",
      });
      this.worker = worker;

      worker.onmessage = (ev: MessageEvent) => {
        const msg = ev.data as {
          type: string;
          id?: number;
          progress?: InitProgress;
          profile?: PlayerProfile;
          modelInfo?: ModelInfo | null;
          response?: MoveResponse;
          error?: string;
        };

        if (msg.type === "progress" && msg.progress) {
          for (const cb of this.progressListeners) {
            cb(msg.progress);
          }
        } else if (msg.type === "ready" && msg.profile) {
          this.profile = msg.profile;
          this.modelInfo = msg.modelInfo ?? null;
          this.progressListeners.clear();
          resolve(msg.profile);
        } else if (msg.type === "result" && msg.id !== undefined && msg.response) {
          const entry = this.pending.get(msg.id);
          if (entry) {
            this.pending.delete(msg.id);
            entry.resolve(msg.response);
          }
        } else if (msg.type === "error") {
          const err = new Error(msg.error || "Browser worker error");
          if (msg.id !== undefined) {
            const entry = this.pending.get(msg.id);
            if (entry) {
              this.pending.delete(msg.id);
              entry.reject(err);
            }
          } else {
            this.initPromise = null;
            reject(err);
          }
        }
      };

      worker.onerror = (ev) => {
        const err = new Error(ev.message || "Web Worker failed to start");
        this.initPromise = null;
        reject(err);
        for (const [, entry] of this.pending) {
          entry.reject(err);
        }
        this.pending.clear();
      };

      worker.postMessage({ type: "init" });
    });

    return this.initPromise;
  }

  async getProfile(): Promise<PlayerProfile> {
    if (this.profile) return this.profile;
    return this.init();
  }

  getModelInfo(): ModelInfo | null {
    return this.modelInfo;
  }

  requestMove(req: MoveRequest, signal?: AbortSignal): Promise<MoveResponse> {
    if (signal?.aborted) {
      return Promise.reject(new DOMException("Aborted", "AbortError"));
    }
    return new Promise<MoveResponse>((resolve, reject) => {
      if (!this.worker) {
        reject(new Error("Browser engine worker not started"));
        return;
      }
      const id = this.nextId++;

      const onAbort = () => {
        if (this.pending.has(id)) {
          this.pending.delete(id);
          reject(new DOMException("Aborted", "AbortError"));
        }
      };
      signal?.addEventListener("abort", onAbort, { once: true });

      this.pending.set(id, {
        resolve: (res) => {
          signal?.removeEventListener("abort", onAbort);
          resolve(res);
        },
        reject: (err) => {
          signal?.removeEventListener("abort", onAbort);
          reject(err);
        },
      });

      this.worker.postMessage({ type: "predict", id, request: req });
    });
  }
}

export function createEngineClient(): EngineClient {
  return new BrowserEngineClient();
}
