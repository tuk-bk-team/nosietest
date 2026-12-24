/**
 * charts.tsx
 * --------------------------------------------------------
 * epsilon 값에 따른 트레이드오프(화질 vs 인식 회피 효과)를 보여주기 위한
 * 아주 작은 SVG 선 그래프입니다. 외부 차트 라이브러리를 새로 설치하지 않고
 * 이 프로젝트의 기존 다크 테마(neutral-950 배경)에 맞춰 직접 그립니다.
 *
 * - 시리즈 1개짜리 그래프라 범례는 따로 두지 않고 제목으로 무엇을 보여주는지
 *   설명합니다.
 * - 각 점에는 <title>로 네이티브 툴팁을 달아서 정확한 값을 바로 확인할 수
 *   있게 했고, 아래에는 접근성을 위해 같은 데이터를 보여주는 표를 접어서
 *   함께 제공합니다.
 */

type ChartPoint = {
  x: number;
  y: number;
};

type LineChartProps = {
  points: ChartPoint[];
  color: string;
  title: string;
  xLabel: string;
  yLabel: string;
  xFormat?: (v: number) => string;
  yFormat?: (v: number) => string;
  thresholdY?: number;
  thresholdLabel?: string;
  height?: number;
};

export function MiniLineChart({
  points,
  color,
  title,
  xLabel,
  yLabel,
  xFormat = (v) => v.toFixed(3),
  yFormat = (v) => v.toFixed(3),
  thresholdY,
  thresholdLabel,
  height = 220,
}: LineChartProps) {
  if (points.length === 0) return null;

  const width = 480;
  const padLeft = 44;
  const padRight = 16;
  const padTop = 16;
  const padBottom = 32;
  const plotW = width - padLeft - padRight;
  const plotH = height - padTop - padBottom;

  const xs = points.map((p) => p.x);
  const ys = points.map((p) => p.y).concat(thresholdY !== undefined ? [thresholdY] : []);
  const xMin = Math.min(...xs);
  const xMax = Math.max(...xs);
  const yMinRaw = Math.min(...ys);
  const yMaxRaw = Math.max(...ys);
  // y축에 약간의 여유(패딩)를 줘서 점이 그래프 가장자리에 딱 붙지 않게 합니다.
  const ySpan = yMaxRaw - yMinRaw || 1;
  const yMin = yMinRaw - ySpan * 0.1;
  const yMax = yMaxRaw + ySpan * 0.1;

  const scaleX = (x: number) => (xMax === xMin ? plotW / 2 : ((x - xMin) / (xMax - xMin)) * plotW);
  const scaleY = (y: number) => plotH - ((y - yMin) / (yMax - yMin)) * plotH;

  const sorted = [...points].sort((a, b) => a.x - b.x);
  const pathD = sorted
    .map((p, i) => `${i === 0 ? "M" : "L"} ${scaleX(p.x).toFixed(2)} ${scaleY(p.y).toFixed(2)}`)
    .join(" ");

  const gridLines = [0, 0.25, 0.5, 0.75, 1];
  const last = sorted[sorted.length - 1];

  return (
    <div>
      <svg
        viewBox={`0 0 ${width} ${height}`}
        className="w-full"
        role="img"
        aria-label={`${title}: ${xLabel}에 따른 ${yLabel} 그래프`}
      >
        <g transform={`translate(${padLeft}, ${padTop})`}>
          {/* 배경 그리드 (튀지 않게 neutral 계열로, 수치 전달 목적이 아니므로 옅게) */}
          {gridLines.map((t) => {
            const y = plotH * t;
            const value = yMax - (yMax - yMin) * t;
            return (
              <g key={t}>
                <line x1={0} x2={plotW} y1={y} y2={y} stroke="#262626" strokeWidth={1} />
                <text x={-8} y={y} fontSize={9} fill="#737373" textAnchor="end" dominantBaseline="middle">
                  {yFormat(value)}
                </text>
              </g>
            );
          })}

          {/* 임계값(threshold) 기준선 */}
          {thresholdY !== undefined && (
            <g>
              <line
                x1={0}
                x2={plotW}
                y1={scaleY(thresholdY)}
                y2={scaleY(thresholdY)}
                stroke="#d97706"
                strokeWidth={1.5}
                strokeDasharray="4 3"
              />
              <text x={plotW} y={scaleY(thresholdY) - 4} fontSize={9} fill="#d97706" textAnchor="end">
                {thresholdLabel ?? "기준선"}
              </text>
            </g>
          )}

          {/* 데이터 라인 */}
          <path d={pathD} fill="none" stroke={color} strokeWidth={2} strokeLinejoin="round" strokeLinecap="round" />

          {/* 데이터 포인트 */}
          {sorted.map((p) => (
            <circle key={`${p.x}-${p.y}`} cx={scaleX(p.x)} cy={scaleY(p.y)} r={4} fill={color}>
              <title>
                {xLabel} {xFormat(p.x)} → {yLabel} {yFormat(p.y)}
              </title>
            </circle>
          ))}

          {/* 마지막 점 값 직접 라벨 */}
          {last && (
            <text
              x={scaleX(last.x) + 6}
              y={scaleY(last.y) - 6}
              fontSize={10}
              fill="#e5e5e5"
              textAnchor="start"
            >
              {yFormat(last.y)}
            </text>
          )}

          {/* x축 틱(각 데이터 포인트의 x값) */}
          {sorted.map((p) => (
            <text
              key={`xtick-${p.x}`}
              x={scaleX(p.x)}
              y={plotH + 16}
              fontSize={9}
              fill="#737373"
              textAnchor="middle"
            >
              {xFormat(p.x)}
            </text>
          ))}
        </g>
      </svg>
      <p className="mt-1 text-center text-[10px] text-neutral-500">
        가로축: {xLabel} · 세로축: {yLabel}
      </p>

      {/* 접근성/정확한 수치 확인용 표 (기본은 접힌 상태) */}
      <details className="mt-2">
        <summary className="cursor-pointer text-[10px] text-neutral-500 hover:text-neutral-300">
          표로 보기
        </summary>
        <table className="mt-1 w-full text-left text-[10px] text-neutral-400">
          <thead>
            <tr className="text-neutral-500">
              <th className="pr-3 font-normal">{xLabel}</th>
              <th className="font-normal">{yLabel}</th>
            </tr>
          </thead>
          <tbody>
            {sorted.map((p) => (
              <tr key={`row-${p.x}-${p.y}`}>
                <td className="pr-3">{xFormat(p.x)}</td>
                <td>{yFormat(p.y)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </details>
    </div>
  );
}
