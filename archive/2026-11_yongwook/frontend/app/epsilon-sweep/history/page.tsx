"use client";

import { useCallback, useEffect, useMemo, useState } from "react";

const BACKEND_URL = "http://localhost:8000";

type TestRecord = {
  id: number;
  created_at: string;
  source_name: string;
  epsilon: number;
  steps: number;
  use_photoguard: boolean;
  threshold: number;
  psnr: number;
  ssim: number;
  cosine_before: Record<string, number>;
  cosine_after: Record<string, number>;
  success: boolean;
  note: string;
};

function average(nums: number[]): number {
  if (nums.length === 0) return 0;
  return nums.reduce((a, b) => a + b, 0) / nums.length;
}

// 같은 그룹(epsilon 등) 안에서, 모델 이름별로 cosine_after 평균을 구합니다.
// (레코드마다 모델 이름이 같다고 가정 - 같은 앙상블로 테스트했다면 항상 같습니다)
function averageCosineByModel(list: TestRecord[]): Record<string, number> {
  const sums: Record<string, number> = {};
  const counts: Record<string, number> = {};
  for (const r of list) {
    for (const [name, cos] of Object.entries(r.cosine_after)) {
      sums[name] = (sums[name] ?? 0) + cos;
      counts[name] = (counts[name] ?? 0) + 1;
    }
  }
  const result: Record<string, number> = {};
  for (const name of Object.keys(sums)) {
    result[name] = sums[name] / counts[name];
  }
  return result;
}

export default function EpsilonSweepHistoryPage() {
  const [records, setRecords] = useState<TestRecord[]>([]);
  const [status, setStatus] = useState<"loading" | "ready" | "error">("loading");
  const [error, setError] = useState<string | null>(null);

  const load = useCallback(async () => {
    setStatus("loading");
    setError(null);
    try {
      const res = await fetch(`${BACKEND_URL}/test_history`);
      if (!res.ok) throw new Error(`서버 오류 (status ${res.status})`);
      const data = await res.json();
      setRecords(data.records ?? []);
      setStatus("ready");
    } catch (e) {
      setError(e instanceof Error ? e.message : "알 수 없는 오류가 발생했습니다.");
      setStatus("error");
    }
  }, []);

  useEffect(() => {
    load();
  }, [load]);

  // epsilon 값별로 몇 번 테스트했고 성공률이 얼마인지 요약합니다.
  const byEpsilon = useMemo(() => {
    const groups = new Map<number, TestRecord[]>();
    for (const r of records) {
      const list = groups.get(r.epsilon) ?? [];
      list.push(r);
      groups.set(r.epsilon, list);
    }
    return Array.from(groups.entries())
      .map(([epsilon, list]) => ({
        epsilon,
        count: list.length,
        successCount: list.filter((r) => r.success).length,
        successRate: (list.filter((r) => r.success).length / list.length) * 100,
        avgPsnr: average(list.map((r) => r.psnr)),
        avgCosineByModel: averageCosineByModel(list),
      }))
      .sort((a, b) => a.epsilon - b.epsilon);
  }, [records]);

  const overallSuccessRate = records.length > 0 ? (records.filter((r) => r.success).length / records.length) * 100 : 0;

  return (
    <div className="min-h-screen bg-neutral-950 text-neutral-100">
      <header className="border-b border-neutral-800 px-6 py-5">
        <h1 className="text-xl font-semibold">누적 테스트 기록</h1>
        <p className="mt-1 text-sm text-neutral-400">
          epsilon 스윕 페이지에서 &quot;얼굴 인식 모델로 테스트&quot;를 누를 때마다 서버(SQLite)에
          기록된 결과입니다. 테스트를 반복할수록 여기에 데이터가 쌓입니다.
        </p>
        <div className="mt-3 flex flex-wrap gap-2">
          <a
            href="/epsilon-sweep"
            className="inline-block rounded-lg border border-neutral-700 px-3 py-1.5 text-xs font-medium text-neutral-300 hover:border-neutral-500 hover:text-white"
          >
            ← epsilon 스윕으로
          </a>
          <button
            onClick={load}
            className="inline-block rounded-lg border border-neutral-700 px-3 py-1.5 text-xs font-medium text-neutral-300 hover:border-neutral-500 hover:text-white"
          >
            ↻ 새로고침
          </button>
          <a
            href={`${BACKEND_URL}/test_history/export.csv`}
            className="inline-block rounded-lg border border-violet-800 bg-violet-950/40 px-3 py-1.5 text-xs font-medium text-violet-200 hover:border-violet-600"
          >
            ⬇ CSV로 내보내기
          </a>
        </div>
      </header>

      <main className="mx-auto max-w-6xl px-6 py-8">
        {status === "loading" && <p className="text-sm text-neutral-400">기록을 불러오는 중...</p>}
        {status === "error" && (
          <div className="mb-6 rounded-lg border border-red-800 bg-red-950/40 px-4 py-3 text-sm text-red-200">
            오류: {error}
          </div>
        )}

        {status === "ready" && records.length === 0 && (
          <p className="text-sm text-neutral-500">
            아직 기록이 없습니다. epsilon 스윕 페이지에서 사진을 올리고 &quot;얼굴 인식 모델로
            테스트&quot;를 눌러보세요.
          </p>
        )}

        {status === "ready" && records.length > 0 && (
          <>
            <section className="mb-8 rounded-xl border border-neutral-800 bg-neutral-900 p-5">
              <h2 className="mb-3 text-sm font-semibold text-neutral-200">
                전체 요약 — 총 {records.length}건 · 전체 회피 성공률 {overallSuccessRate.toFixed(1)}%
              </h2>
              <table className="w-full text-left text-xs">
                <thead>
                  <tr className="border-b border-neutral-800 text-neutral-500">
                    <th className="py-2 pr-4 font-normal">epsilon</th>
                    <th className="py-2 pr-4 font-normal">테스트 횟수</th>
                    <th className="py-2 pr-4 font-normal">회피 성공</th>
                    <th className="py-2 pr-4 font-normal">성공률</th>
                    <th className="py-2 pr-4 font-normal">평균 PSNR</th>
                    <th className="py-2 pr-4 font-normal">모델별 평균 유사도(공격 후)</th>
                  </tr>
                </thead>
                <tbody>
                  {byEpsilon.map((g) => (
                    <tr key={g.epsilon} className="border-b border-neutral-900 text-neutral-300">
                      <td className="py-2 pr-4">{g.epsilon}</td>
                      <td className="py-2 pr-4">{g.count}</td>
                      <td className="py-2 pr-4">{g.successCount}</td>
                      <td className="py-2 pr-4">
                        <span className={g.successRate >= 50 ? "text-emerald-300" : "text-red-300"}>
                          {g.successRate.toFixed(1)}%
                        </span>
                      </td>
                      <td className="py-2 pr-4">{g.avgPsnr.toFixed(1)} dB</td>
                      <td className="py-2 pr-4">
                        <ul className="space-y-0.5">
                          {Object.entries(g.avgCosineByModel).map(([name, cos]) => (
                            <li key={name} className="text-neutral-400">
                              {name}: <span className="text-neutral-200">{cos.toFixed(3)}</span>
                            </li>
                          ))}
                        </ul>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </section>

            <section className="rounded-xl border border-neutral-800 bg-neutral-900 p-5">
              <h2 className="mb-3 text-sm font-semibold text-neutral-200">전체 기록 (최신순)</h2>
              <div className="overflow-x-auto">
                <table className="w-full min-w-[900px] text-left text-xs">
                  <thead>
                    <tr className="border-b border-neutral-800 text-neutral-500">
                      <th className="py-2 pr-4 font-normal">시간</th>
                      <th className="py-2 pr-4 font-normal">파일명</th>
                      <th className="py-2 pr-4 font-normal">epsilon</th>
                      <th className="py-2 pr-4 font-normal">steps</th>
                      <th className="py-2 pr-4 font-normal">PhotoGuard</th>
                      <th className="py-2 pr-4 font-normal">기준</th>
                      <th className="py-2 pr-4 font-normal">PSNR</th>
                      <th className="py-2 pr-4 font-normal">SSIM</th>
                      <th className="py-2 pr-4 font-normal">전체 판정</th>
                      <th className="py-2 pr-4 font-normal">모델별 유사도/판정(공격 후)</th>
                    </tr>
                  </thead>
                  <tbody>
                    {records.map((r) => (
                      <tr key={r.id} className="border-b border-neutral-900 text-neutral-300">
                        <td className="py-2 pr-4 text-neutral-500">{r.created_at}</td>
                        <td className="py-2 pr-4">{r.source_name}</td>
                        <td className="py-2 pr-4">{r.epsilon}</td>
                        <td className="py-2 pr-4">{r.steps}</td>
                        <td className="py-2 pr-4">{r.use_photoguard ? "O" : "-"}</td>
                        <td className="py-2 pr-4">{r.threshold}</td>
                        <td className="py-2 pr-4">{r.psnr.toFixed(1)}</td>
                        <td className="py-2 pr-4">{r.ssim.toFixed(3)}</td>
                        <td className="py-2 pr-4">
                          <span className={r.success ? "text-emerald-300" : "text-red-300"}>
                            {r.success ? "성공" : "실패"}
                          </span>
                        </td>
                        <td className="py-2 pr-4">
                          <ul className="space-y-0.5">
                            {Object.entries(r.cosine_after).map(([name, cos]) => {
                              const modelSuccess = cos < r.threshold;
                              return (
                                <li key={name} className="text-neutral-400">
                                  {name}: {cos.toFixed(3)} (
                                  <span className={modelSuccess ? "text-emerald-300" : "text-red-300"}>
                                    {modelSuccess ? "성공" : "실패"}
                                  </span>
                                  )
                                </li>
                              );
                            })}
                          </ul>
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </section>
          </>
        )}
      </main>
    </div>
  );
}
