"use client";

import { useCallback, useEffect, useState } from "react";
import { MiniLineChart } from "@/lib/charts";

// 백엔드(FastAPI) 주소. GCP VM에 올려서 돌리는 걸 기준으로 합니다.
const BACKEND_URL = "http://localhost:8000";

type HealthState = {
  status: "checking" | "online" | "offline";
  faceModels: string[];
  photoguardAvailable: boolean;
};

type ProtectMetrics = {
  face_cosine_before: Record<string, number>;
  face_cosine_after: Record<string, number>;
  photoguard_used: boolean;
  photoguard_latent_distance: number | null;
  psnr: number;
  ssim: number;
};

type ProtectResponse = {
  protected_image_base64: string;
  metrics: ProtectMetrics;
  warnings: string[];
  elapsed_seconds: number;
};

type VerifyResponse = {
  cosine: Record<string, number>;
  success_per_model: Record<string, boolean>;
  success: boolean;
  threshold: number;
  warnings: string[];
};

type SweepResult = {
  epsilon: number;
  protected_image_base64?: string;
  metrics?: ProtectMetrics;
  warnings?: string[];
  elapsed_seconds?: number;
  error?: string;
  verifyStatus: "idle" | "testing" | "done" | "error";
  verifyResult?: VerifyResponse;
  verifyError?: string;
  logStatus: "idle" | "saving" | "saved" | "error";
  logError?: string;
};

// "0.01, 0.02, 0.04" 같은 입력을 숫자 배열로 바꿔줍니다. (중복 제거, 오름차순 정렬,
// CPU에서 너무 오래 걸리지 않도록 최대 15개까지만 허용)
function parseEpsilonList(text: string): number[] {
  const values = text
    .split(",")
    .map((s) => parseFloat(s.trim()))
    .filter((v) => !Number.isNaN(v) && v > 0 && v <= 1);
  const unique = Array.from(new Set(values));
  unique.sort((a, b) => a - b);
  return unique.slice(0, 15);
}

function average(nums: number[]): number {
  if (nums.length === 0) return 0;
  return nums.reduce((a, b) => a + b, 0) / nums.length;
}

function base64ToBlob(base64: string, contentType: string): Blob {
  const byteChars = atob(base64);
  const byteNumbers = new Array(byteChars.length);
  for (let i = 0; i < byteChars.length; i++) {
    byteNumbers[i] = byteChars.charCodeAt(i);
  }
  const byteArray = new Uint8Array(byteNumbers);
  return new Blob([byteArray], { type: contentType });
}

export default function EpsilonSweepPage() {
  const [health, setHealth] = useState<HealthState>({
    status: "checking",
    faceModels: [],
    photoguardAvailable: false,
  });

  const [selectedFile, setSelectedFile] = useState<File | null>(null);
  const [originalUrl, setOriginalUrl] = useState<string | null>(null);
  const [fileName, setFileName] = useState("");

  const [epsilonText, setEpsilonText] = useState("0.01,0.02,0.03,0.04,0.06,0.08");
  const [steps, setSteps] = useState(30);
  const [usePhotoguard, setUsePhotoguard] = useState(false);
  const [verifyThreshold, setVerifyThreshold] = useState(0.5);

  const [isRunning, setIsRunning] = useState(false);
  const [progress, setProgress] = useState({ done: 0, total: 0 });
  const [error, setError] = useState<string | null>(null);
  const [results, setResults] = useState<SweepResult[]>([]);

  const checkHealth = useCallback(async () => {
    setHealth((prev) => ({ ...prev, status: "checking" }));
    try {
      const res = await fetch(`${BACKEND_URL}/health`);
      if (!res.ok) throw new Error(`status ${res.status}`);
      const data = await res.json();
      setHealth({
        status: "online",
        faceModels: data.face_models ?? [],
        photoguardAvailable: !!data.photoguard_available,
      });
    } catch {
      setHealth({ status: "offline", faceModels: [], photoguardAvailable: false });
    }
  }, []);

  // 처음 페이지를 열었을 때 백엔드 상태를 한 번 확인합니다.
  useEffect(() => {
    checkHealth();
  }, [checkHealth]);

  const handleFile = useCallback((file: File) => {
    setSelectedFile(file);
    setFileName(file.name);
    setResults([]);
    setError(null);
    setOriginalUrl(URL.createObjectURL(file));
  }, []);

  const handleFileInput = (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (file) handleFile(file);
  };

  const handleDrop = (e: React.DragEvent<HTMLDivElement>) => {
    e.preventDefault();
    const file = e.dataTransfer.files?.[0];
    if (file) handleFile(file);
  };

  const updateResult = useCallback((epsilon: number, patch: Partial<SweepResult>) => {
    setResults((prev) => prev.map((r) => (r.epsilon === epsilon ? { ...r, ...patch } : r)));
  }, []);

  const downloadImage = useCallback((base64: string, filename: string) => {
    const link = document.createElement("a");
    link.href = `data:image/png;base64,${base64}`;
    link.download = filename;
    document.body.appendChild(link);
    link.click();
    document.body.removeChild(link);
  }, []);

  // epsilon 값 목록을 하나씩 순서대로 /protect에 보내서 각각의 보호된 이미지를 만듭니다.
  const runSweep = useCallback(async () => {
    if (!selectedFile) return;
    const epsList = parseEpsilonList(epsilonText);
    if (epsList.length === 0) {
      setError("epsilon 값을 하나 이상 입력해주세요 (예: 0.01,0.02,0.04). 0보다 크고 1 이하인 숫자만 됩니다.");
      return;
    }

    setIsRunning(true);
    setError(null);
    setResults([]);
    setProgress({ done: 0, total: epsList.length });

    for (const eps of epsList) {
      try {
        const form = new FormData();
        form.append("file", selectedFile);
        form.append("epsilon", String(eps));
        form.append("steps", String(steps));
        form.append("use_photoguard", String(usePhotoguard));
        // 조기종료를 꺼서(-1) epsilon 값마다 steps를 끝까지 똑같이 돌립니다.
        // 그래야 "epsilon이 커질수록 어떻게 바뀌는지"를 공정하게 비교할 수 있습니다.
        form.append("target_cosine", "-1");
        form.append("snapshot_steps", "");

        const res = await fetch(`${BACKEND_URL}/protect`, { method: "POST", body: form });
        if (!res.ok) {
          const errBody = await res.json().catch(() => null);
          throw new Error(errBody?.error ?? `서버 오류 (status ${res.status})`);
        }
        const data: ProtectResponse = await res.json();
        setResults((prev) => [
          ...prev,
          {
            epsilon: eps,
            protected_image_base64: data.protected_image_base64,
            metrics: data.metrics,
            warnings: data.warnings,
            elapsed_seconds: data.elapsed_seconds,
            verifyStatus: "idle",
            logStatus: "idle",
          },
        ]);
      } catch (e) {
        setResults((prev) => [
          ...prev,
          {
            epsilon: eps,
            error: e instanceof Error ? e.message : "알 수 없는 오류가 발생했습니다.",
            verifyStatus: "idle",
            logStatus: "idle",
          },
        ]);
      } finally {
        setProgress((prev) => ({ ...prev, done: prev.done + 1 }));
      }
    }

    setIsRunning(false);
  }, [selectedFile, epsilonText, steps, usePhotoguard]);

  // 결과 이미지를 원본과 다시 독립적으로 비교해서 "얼굴 인식 성공/실패"를 판정하고,
  // 그 결과를 누적 데이터셋에 기록합니다.
  const testAgainstModel = useCallback(
    async (result: SweepResult) => {
      if (!selectedFile || !result.protected_image_base64 || !result.metrics) return;
      updateResult(result.epsilon, { verifyStatus: "testing", verifyError: undefined });

      let verifyData: VerifyResponse;
      try {
        const candidateBlob = base64ToBlob(result.protected_image_base64, "image/png");
        const form = new FormData();
        form.append("original_file", selectedFile);
        form.append("candidate_file", candidateBlob, "candidate.png");
        form.append("threshold", String(verifyThreshold));

        const res = await fetch(`${BACKEND_URL}/verify`, { method: "POST", body: form });
        if (!res.ok) {
          const errBody = await res.json().catch(() => null);
          throw new Error(errBody?.error ?? `검증 서버 오류 (status ${res.status})`);
        }
        verifyData = await res.json();
        updateResult(result.epsilon, { verifyStatus: "done", verifyResult: verifyData });
      } catch (e) {
        updateResult(result.epsilon, {
          verifyStatus: "error",
          verifyError: e instanceof Error ? e.message : "검증에 실패했습니다.",
        });
        return;
      }

      // 검증이 끝나면 바로 결과를 누적 데이터셋(SQLite)에 기록합니다.
      updateResult(result.epsilon, { logStatus: "saving", logError: undefined });
      try {
        const logForm = new FormData();
        logForm.append("source_name", fileName || "image");
        logForm.append("epsilon", String(result.epsilon));
        logForm.append("steps", String(steps));
        logForm.append("use_photoguard", String(usePhotoguard));
        logForm.append("threshold", String(verifyThreshold));
        logForm.append("psnr", String(result.metrics.psnr));
        logForm.append("ssim", String(result.metrics.ssim));
        logForm.append("cosine_before", JSON.stringify(result.metrics.face_cosine_before));
        logForm.append("cosine_after", JSON.stringify(verifyData.cosine));
        logForm.append("success", String(verifyData.success));
        logForm.append("note", "epsilon-sweep 페이지에서 자동 기록됨");

        const logRes = await fetch(`${BACKEND_URL}/log_test`, { method: "POST", body: logForm });
        if (!logRes.ok) throw new Error(`기록 서버 오류 (status ${logRes.status})`);
        updateResult(result.epsilon, { logStatus: "saved" });
      } catch (e) {
        updateResult(result.epsilon, {
          logStatus: "error",
          logError: e instanceof Error ? e.message : "기록 저장에 실패했습니다.",
        });
      }
    },
    [selectedFile, fileName, steps, usePhotoguard, verifyThreshold, updateResult]
  );

  const chartPoints = results
    .filter((r) => r.metrics)
    .map((r) => ({
      epsilon: r.epsilon,
      avgCosineAfter: average(Object.values(r.metrics!.face_cosine_after)),
      psnr: r.metrics!.psnr,
    }));

  return (
    <div className="min-h-screen bg-neutral-950 text-neutral-100">
      <header className="border-b border-neutral-800 px-6 py-5">
        <h1 className="text-xl font-semibold">epsilon 스윕 실험</h1>
        <p className="mt-1 text-sm text-neutral-400">
          사진 1장을 올리면 epsilon(섭동 크기) 값마다 보호된 이미지를 각각 만들어서 한 번에
          비교할 수 있습니다. 각 결과는 바로 다운로드할 수 있고, &quot;얼굴 인식 모델로
          테스트&quot; 버튼을 누르면 원본과 독립적으로 다시 비교해서 성공/실패를 판정하고 그
          기록이 누적 데이터셋에 저장됩니다.
        </p>
        <div className="mt-3 flex flex-wrap gap-2">
          <a
            href="/"
            className="inline-block rounded-lg border border-neutral-700 px-3 py-1.5 text-xs font-medium text-neutral-300 hover:border-neutral-500 hover:text-white"
          >
            ← 메인으로
          </a>
          <a
            href="/epsilon-sweep/history"
            className="inline-block rounded-lg border border-violet-800 bg-violet-950/40 px-3 py-1.5 text-xs font-medium text-violet-200 hover:border-violet-600"
          >
            → 누적된 테스트 기록 보기
          </a>
        </div>
      </header>

      <main className="mx-auto max-w-6xl px-6 py-8">
        {/* 백엔드 상태 */}
        <div className="mb-6 rounded-lg border border-neutral-800 bg-neutral-900 px-4 py-3 text-sm">
          {health.status === "checking" && <p className="text-neutral-400">백엔드 서버 상태 확인 중...</p>}
          {health.status === "offline" && (
            <div className="text-amber-300">
              <p className="font-medium">백엔드 서버에 연결할 수 없습니다.</p>
              <button
                onClick={checkHealth}
                className="mt-2 rounded-md border border-amber-700 px-2 py-1 text-xs text-amber-200 hover:border-amber-500"
              >
                다시 확인
              </button>
            </div>
          )}
          {health.status === "online" && (
            <p className="text-emerald-300">
              ✓ 백엔드 연결됨 — 얼굴 인식 모델 {health.faceModels.length}개 ({health.faceModels.join(", ")})
              {" · "}
              PhotoGuard {health.photoguardAvailable ? "사용 가능" : "사용 불가"}
            </p>
          )}
        </div>

        {/* 업로드 영역 */}
        <div
          onDrop={handleDrop}
          onDragOver={(e) => e.preventDefault()}
          className="mb-6 flex flex-col items-center justify-center rounded-xl border-2 border-dashed border-neutral-700 bg-neutral-900 px-6 py-10 text-center"
        >
          <p className="mb-3 text-sm text-neutral-400">
            보호하고 싶은 사진을 끌어다 놓거나, 아래 버튼으로 선택하세요.
          </p>
          <label className="cursor-pointer rounded-lg bg-neutral-100 px-4 py-2 text-sm font-medium text-neutral-900 hover:bg-white">
            사진 선택
            <input type="file" accept="image/*" className="hidden" onChange={handleFileInput} />
          </label>
          {fileName && <p className="mt-3 text-xs text-neutral-500">선택한 파일: {fileName}</p>}
        </div>

        {/* 옵션 */}
        {originalUrl && (
          <div className="mb-6 grid grid-cols-1 gap-4 rounded-xl border border-neutral-800 bg-neutral-900 p-4 sm:grid-cols-2">
            <label className="flex flex-col gap-1 text-xs text-neutral-400 sm:col-span-2">
              테스트할 epsilon 값들 (쉼표로 구분, 최대 15개)
              <input
                type="text"
                value={epsilonText}
                onChange={(e) => setEpsilonText(e.target.value)}
                placeholder="0.01,0.02,0.03,0.04,0.06,0.08"
                className="rounded-md border border-neutral-700 bg-neutral-950 px-2 py-1 text-neutral-200"
              />
              <span className="text-neutral-500">값이 클수록 공격 효과↑, 화질 저하↑. 값마다 서버에 한 번씩 요청을 보냅니다.</span>
            </label>
            <label className="flex flex-col gap-1 text-xs text-neutral-400">
              반복 횟수 (steps): {steps}
              <input
                type="range"
                min={5}
                max={80}
                step={5}
                value={steps}
                onChange={(e) => setSteps(parseInt(e.target.value, 10))}
              />
            </label>
            <label className="flex items-center gap-2 text-xs text-neutral-400">
              <input
                type="checkbox"
                checked={usePhotoguard}
                disabled={!health.photoguardAvailable}
                onChange={(e) => setUsePhotoguard(e.target.checked)}
              />
              PhotoGuard도 같이 적용 {!health.photoguardAvailable && "(현재 사용 불가)"}
            </label>
            <label className="flex flex-col gap-1 text-xs text-neutral-400 sm:col-span-2">
              얼굴 인식 판정 기준(threshold): {verifyThreshold.toFixed(2)}
              <input
                type="range"
                min={0.1}
                max={0.9}
                step={0.05}
                value={verifyThreshold}
                onChange={(e) => setVerifyThreshold(parseFloat(e.target.value))}
              />
              <span className="text-neutral-500">
                &quot;얼굴 인식 모델로 테스트&quot;를 누를 때, 코사인 유사도가 이 값보다 낮으면 그
                모델에서는 인식 회피 성공으로 판정합니다.
              </span>
            </label>
          </div>
        )}

        {originalUrl && (
          <button
            onClick={runSweep}
            disabled={isRunning || health.status !== "online"}
            className="mb-4 rounded-lg bg-emerald-600 px-4 py-2 text-sm font-medium text-white hover:bg-emerald-500 disabled:cursor-not-allowed disabled:bg-neutral-700 disabled:text-neutral-400"
          >
            {isRunning ? `처리 중... (${progress.done}/${progress.total})` : "epsilon 스윕 시작"}
          </button>
        )}

        {error && (
          <div className="mb-6 rounded-lg border border-red-800 bg-red-950/40 px-4 py-3 text-sm text-red-200">
            오류: {error}
          </div>
        )}

        {originalUrl && (
          <div className="mb-8">
            <h2 className="mb-2 text-sm font-semibold text-neutral-300">원본 사진</h2>
            <div className="max-w-xs overflow-hidden rounded-xl border border-neutral-800 bg-neutral-900">
              {/* eslint-disable-next-line @next/next/no-img-element */}
              <img src={originalUrl} alt="원본 사진" className="w-full" />
            </div>
          </div>
        )}

        {/* epsilon별 결과 카드 */}
        {results.length > 0 && (
          <section className="mb-10">
            <h2 className="mb-3 text-sm font-semibold text-neutral-300">epsilon별 결과</h2>
            <div className="grid grid-cols-1 gap-5 sm:grid-cols-2 lg:grid-cols-3">
              {results.map((r) => (
                <div key={r.epsilon} className="overflow-hidden rounded-xl border border-neutral-800 bg-neutral-900">
                  <div className="flex items-center justify-between px-3 py-2 text-xs">
                    <span className="font-medium text-neutral-200">epsilon = {r.epsilon}</span>
                    {r.metrics && (
                      <span className="text-neutral-500">
                        PSNR {r.metrics.psnr.toFixed(1)}dB · SSIM {r.metrics.ssim.toFixed(3)}
                      </span>
                    )}
                  </div>

                  {r.error ? (
                    <div className="px-3 py-6 text-center text-xs text-red-300">오류: {r.error}</div>
                  ) : r.protected_image_base64 ? (
                    <>
                      {/* eslint-disable-next-line @next/next/no-img-element */}
                      <img
                        src={`data:image/png;base64,${r.protected_image_base64}`}
                        alt={`epsilon ${r.epsilon} 보호 결과`}
                        className="w-full"
                      />
                      <div className="space-y-2 px-3 py-3">
                        <button
                          onClick={() => downloadImage(r.protected_image_base64!, `protected_eps${r.epsilon}_${fileName || "image"}.png`)}
                          className="w-full rounded-md border border-neutral-700 px-2 py-1.5 text-[11px] font-medium text-neutral-200 hover:border-emerald-500 hover:text-emerald-300"
                        >
                          ⬇ 다운로드
                        </button>

                        {r.metrics && (
                          <ul className="space-y-0.5 text-[10px] text-neutral-500">
                            {Object.keys(r.metrics.face_cosine_after).map((name) => (
                              <li key={name}>
                                {name}: {r.metrics!.face_cosine_before[name]?.toFixed(3)} →{" "}
                                <span className="text-neutral-300">{r.metrics!.face_cosine_after[name]?.toFixed(3)}</span>
                              </li>
                            ))}
                          </ul>
                        )}

                        <button
                          onClick={() => testAgainstModel(r)}
                          disabled={r.verifyStatus === "testing"}
                          className="w-full rounded-md border border-sky-800 bg-sky-950/40 px-2 py-1.5 text-[11px] font-medium text-sky-200 hover:border-sky-600 disabled:cursor-not-allowed disabled:opacity-60"
                        >
                          {r.verifyStatus === "testing" ? "테스트 중..." : "얼굴 인식 모델로 테스트"}
                        </button>

                        {r.verifyStatus === "error" && (
                          <p className="text-[10px] text-red-300">검증 오류: {r.verifyError}</p>
                        )}

                        {r.verifyStatus === "done" && r.verifyResult && (
                          <div className="rounded-md border border-neutral-800 bg-black/30 px-2 py-2">
                            <p
                              className={`text-[11px] font-semibold ${
                                r.verifyResult.success ? "text-emerald-300" : "text-red-300"
                              }`}
                            >
                              판정: {r.verifyResult.success ? "인식 회피 성공" : "인식 실패(여전히 인식됨)"}
                            </p>
                            <ul className="mt-1 space-y-0.5 text-[10px] text-neutral-500">
                              {Object.entries(r.verifyResult.cosine).map(([name, cos]) => (
                                <li key={name}>
                                  {name}: {cos.toFixed(3)} (
                                  {r.verifyResult!.success_per_model[name] ? "회피" : "인식됨"})
                                </li>
                              ))}
                            </ul>
                            <p className="mt-1 text-[10px] text-neutral-600">
                              {r.logStatus === "saving" && "기록 저장 중..."}
                              {r.logStatus === "saved" && "✓ 누적 데이터셋에 저장됨"}
                              {r.logStatus === "error" && `기록 저장 실패: ${r.logError}`}
                            </p>
                          </div>
                        )}
                      </div>
                    </>
                  ) : (
                    <div className="px-3 py-6 text-center text-xs text-neutral-500">처리 중...</div>
                  )}
                </div>
              ))}
            </div>
          </section>
        )}

        {/* 트레이드오프 그래프: epsilon이 커질수록 화질과 인식 회피가 어떻게 바뀌는지 */}
        {chartPoints.length >= 2 && (
          <section className="rounded-xl border border-neutral-800 bg-neutral-900 p-5">
            <h2 className="mb-4 text-sm font-semibold text-neutral-200">epsilon에 따른 트레이드오프</h2>
            <div className="grid grid-cols-1 gap-8 sm:grid-cols-2">
              <div>
                <p className="mb-2 text-xs text-neutral-400">
                  평균 코사인 유사도 (낮을수록 인식 회피 효과가 큼 · 공격 직후 모델 내부 기준)
                </p>
                <MiniLineChart
                  points={chartPoints.map((p) => ({ x: p.epsilon, y: p.avgCosineAfter }))}
                  color="#34d399"
                  title="epsilon에 따른 평균 코사인 유사도"
                  xLabel="epsilon"
                  yLabel="평균 코사인 유사도"
                  thresholdY={verifyThreshold}
                  thresholdLabel={`판정 기준 ${verifyThreshold.toFixed(2)}`}
                />
              </div>
              <div>
                <p className="mb-2 text-xs text-neutral-400">화질(PSNR, 높을수록 원본과 비슷해 보임)</p>
                <MiniLineChart
                  points={chartPoints.map((p) => ({ x: p.epsilon, y: p.psnr }))}
                  color="#38bdf8"
                  title="epsilon에 따른 화질(PSNR)"
                  xLabel="epsilon"
                  yLabel="PSNR (dB)"
                  yFormat={(v) => v.toFixed(1)}
                />
              </div>
            </div>
          </section>
        )}
      </main>
    </div>
  );
}
