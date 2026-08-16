import { riskLevel } from "../lib/utils";

const ARC_LENGTH = Math.PI * 100; // semicircle radius = 100

export function RiskGauge({ probability }: { probability: number }) {
  const clamped = Math.min(1, Math.max(0, probability));
  const level = riskLevel(clamped);
  const filled = clamped * ARC_LENGTH;

  return (
    <div className="flex flex-col items-center">
      <svg viewBox="0 0 240 150" className="w-full max-w-xs" role="img" aria-label="risk gauge">
        {/* Track */}
        <path
          d="M 20 130 A 100 100 0 0 1 220 130"
          fill="none"
          stroke="#1e293b"
          strokeWidth={18}
          strokeLinecap="round"
        />
        {/* Value */}
        <path
          d="M 20 130 A 100 100 0 0 1 220 130"
          fill="none"
          stroke={level.hex}
          strokeWidth={18}
          strokeLinecap="round"
          strokeDasharray={`${filled} ${ARC_LENGTH}`}
          style={{ transition: "stroke-dasharray 500ms ease, stroke 300ms ease" }}
        />
        <text
          x="120"
          y="118"
          textAnchor="middle"
          className="tabular-nums"
          fontSize="40"
          fontWeight={700}
          fill={level.hex}
        >
          {clamped.toFixed(2)}
        </text>
        <text x="120" y="140" textAnchor="middle" fontSize="12" fill="#94a3b8">
          fraud probability
        </text>
      </svg>
      <div className={`mt-1 text-lg font-semibold ${level.color}`}>{level.label}</div>
    </div>
  );
}
