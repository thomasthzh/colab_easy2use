import React from 'react';

export function formatCuDisplay(
  value: number | null | undefined,
  mode: 'summary' | 'ledger' | 'adaptive' = 'summary'
): string {
  if (typeof value !== 'number' || !Number.isFinite(value)) return '—';
  if (mode === 'ledger') return value.toFixed(4);
  if (mode === 'adaptive' && value > 0 && value < 0.01) {
    const mcu = value * 1000;
    return `${mcu.toFixed(mcu < 1 ? 2 : 1)} mCU`;
  }
  return value.toFixed(2);
}

interface MetricNumberProps {
  value: number | null | undefined;
  decimals?: number;
  unit?: string;
  hero?: boolean;
  className?: string;
}

/**
 * Precision tabular-nums readout using Intl.NumberFormat.formatToParts().
 * Renders em-dash ("—") for null/NaN rather than fabricating 0.00.
 */
export const MetricNumber: React.FC<MetricNumberProps> = ({
  value,
  decimals = 2,
  unit,
  hero: _hero = false,
  className = '',
}) => {
  if (typeof value !== 'number' || !Number.isFinite(value)) {
    return (
      <span className={`tabular-nums text-lab-muted ${className}`} aria-label="unavailable">
        —
      </span>
    );
  }

  const formatter = new Intl.NumberFormat('en-US', {
    minimumFractionDigits: decimals,
    maximumFractionDigits: decimals,
  });
  const parts = formatter.formatToParts(value);

  return (
    <span className={`tabular-nums inline-flex items-baseline gap-1 ${className}`}>
      <span>
        {parts.map((p, idx) => (
          <span key={idx}>{p.value}</span>
        ))}
      </span>
      {unit && <span className="text-xs font-normal text-lab-muted">{unit}</span>}
    </span>
  );
};
