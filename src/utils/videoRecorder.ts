export interface RecordableScene {
  getWebGLCanvas: () => HTMLCanvasElement;
  drawHudOverlay: (
    ctx: CanvasRenderingContext2D,
    width: number,
    height: number,
    options?: { includeCaption?: boolean }
  ) => void;
}

export interface VideoRecordOptions {
  mode: 'cycle' | 'manual';
  cycles: 1 | 2 | 3;
  resolution: '720p' | '1080p';
  fps: 30 | 60;
  includeHud: boolean;
  exerciseName: string;
}

export interface VideoRecordResult {
  filename: string;
  durationSec: number;
  mimeType: string;
  sizeBytes: number;
}

function pickMimeType(): { mimeType: string; ext: string } {
  const candidates = [
    { mimeType: 'video/mp4;codecs=avc1.42E01E', ext: 'mp4' },
    { mimeType: 'video/mp4', ext: 'mp4' },
    { mimeType: 'video/webm;codecs=vp9', ext: 'webm' },
    { mimeType: 'video/webm;codecs=vp8', ext: 'webm' },
    { mimeType: 'video/webm', ext: 'webm' },
  ];
  if (typeof MediaRecorder === 'undefined') {
    return { mimeType: '', ext: 'webm' };
  }
  for (const c of candidates) {
    if (MediaRecorder.isTypeSupported(c.mimeType)) {
      return c;
    }
  }
  return { mimeType: '', ext: 'webm' };
}

export class ViewportVideoRecorder {
  private recorder: MediaRecorder | null = null;
  private chunks: BlobPart[] = [];
  private rafId = 0;
  private startTime = 0;
  private recording = false;
  private stopResolver: ((res: VideoRecordResult) => void) | null = null;
  private activeOptions: VideoRecordOptions | null = null;
  private chosenMime = { mimeType: '', ext: 'webm' };

  public isRecording(): boolean {
    return this.recording;
  }

  public start(
    sceneManager: RecordableScene,
    options: VideoRecordOptions,
    onTick?: (elapsedSec: number) => void
  ): Promise<VideoRecordResult> {
    if (this.recording) {
      return Promise.reject(new Error('已在录制中'));
    }
    if (typeof MediaRecorder === 'undefined') {
      return Promise.reject(new Error('当前浏览器不支持 MediaRecorder 视频录制'));
    }

    const sourceCanvas = sceneManager.getWebGLCanvas();
    const srcW = Math.max(2, sourceCanvas.width);
    const srcH = Math.max(2, sourceCanvas.height);

    const targetH = options.resolution === '1080p' ? 1080 : 720;
    const rawW = Math.round((srcW / srcH) * targetH);
    const outW = rawW % 2 === 0 ? rawW : rawW + 1;
    const outH = targetH;

    const compCanvas = document.createElement('canvas');
    compCanvas.width = outW;
    compCanvas.height = outH;
    const ctx = compCanvas.getContext('2d');
    if (!ctx) {
      return Promise.reject(new Error('无法创建离屏画布上下文'));
    }

    this.chosenMime = pickMimeType();
    const stream = compCanvas.captureStream(options.fps);
    const bitrate = options.resolution === '1080p' ? 6_500_000 : 3_800_000;

    const recorderOpts: MediaRecorderOptions = {
      videoBitsPerSecond: bitrate,
    };
    if (this.chosenMime.mimeType) {
      recorderOpts.mimeType = this.chosenMime.mimeType;
    }

    this.chunks = [];
    this.activeOptions = options;
    this.recorder = new MediaRecorder(stream, recorderOpts);
    this.recording = true;
    this.startTime = performance.now();

    const drawFrame = () => {
      if (!this.recording) return;
      ctx.drawImage(sourceCanvas, 0, 0, outW, outH);
      if (options.includeHud) {
        sceneManager.drawHudOverlay(ctx, outW, outH, { includeCaption: true });
      }
      if (onTick) {
        onTick((performance.now() - this.startTime) / 1000);
      }
      this.rafId = requestAnimationFrame(drawFrame);
    };

    return new Promise<VideoRecordResult>((resolve, reject) => {
      this.stopResolver = resolve;
      if (!this.recorder) {
        reject(new Error('Recorder 初始化失败'));
        return;
      }

      this.recorder.ondataavailable = (ev) => {
        if (ev.data && ev.data.size > 0) {
          this.chunks.push(ev.data);
        }
      };

      this.recorder.onerror = () => {
        this.cleanup();
        reject(new Error('视频录制过程中发生错误'));
      };

      this.recorder.onstop = () => {
        const durationSec = (performance.now() - this.startTime) / 1000;
        const mime = this.chosenMime.mimeType || 'video/webm';
        const blob = new Blob(this.chunks, { type: mime });
        const safeName = (this.activeOptions?.exerciseName || 'motion')
          .replace(/[^\u4e00-\u9fa5a-zA-Z0-9_-]+/g, '_');
        const ts = new Date().toISOString().slice(11, 19).replace(/:/g, '');
        const filename = `OsteoFit_${safeName}_${ts}.${this.chosenMime.ext}`;

        const url = URL.createObjectURL(blob);
        const a = document.createElement('a');
        a.href = url;
        a.download = filename;
        document.body.appendChild(a);
        a.click();
        document.body.removeChild(a);
        setTimeout(() => URL.revokeObjectURL(url), 5000);

        const result: VideoRecordResult = {
          filename,
          durationSec,
          mimeType: mime,
          sizeBytes: blob.size,
        };
        const resFn = this.stopResolver;
        this.cleanup();
        if (resFn) resFn(result);
      };

      this.recorder.start(120);
      this.rafId = requestAnimationFrame(drawFrame);
    });
  }

  public stop(): void {
    if (!this.recording || !this.recorder) return;
    this.recording = false;
    cancelAnimationFrame(this.rafId);
    if (this.recorder.state !== 'inactive') {
      this.recorder.stop();
    }
  }

  private cleanup(): void {
    this.recording = false;
    cancelAnimationFrame(this.rafId);
    this.recorder = null;
    this.chunks = [];
    this.stopResolver = null;
  }
}
