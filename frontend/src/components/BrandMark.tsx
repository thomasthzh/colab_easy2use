import React from 'react';

export type BrandSignal = 'sim' | 'active' | 'live';

interface BrandMarkProps {
  size?: number;
  signal?: BrandSignal;
  className?: string;
}

const SIGNAL_VAR: Record<BrandSignal, string> = {
  sim: 'var(--sig-sim)',
  active: 'var(--sig-active)',
  live: 'var(--sig-live)',
};

/**
 * Braun × Bauhaus Solid-Cut C-E Core signature emblem.
 * Pure architectural SVG: thick geometric C arc, negative-space E tongue bar,
 * and a solid pulsing signal orb seated in the cut gap. Zero gradients, zero filters.
 */
export const BrandMark: React.FC<BrandMarkProps> = ({
  size = 24,
  signal = 'sim',
  className,
}) => {
  const sigColor = SIGNAL_VAR[signal];
  const showHalo = size >= 32;
  return (
    <svg
      xmlns="http://www.w3.org/2000/svg"
      viewBox="0 0 24 24"
      width={size}
      height={size}
      fill="none"
      aria-hidden="true"
      className={className}
    >
      {/* Solid-cut geometric C ring (center 11.4,12; R=9.6, r=5.2; ±42° cut) */}
      <path
        d="M18.53 5.58 A9.6 9.6 0 1 0 18.53 18.42 L15.26 15.48 A5.2 5.2 0 1 1 15.26 8.52 Z"
        fill="currentColor"
      />
      {/* Negative-space E tongue bar */}
      <rect x="8.2" y="10.25" width="5.4" height="3.5" rx="1.2" fill="currentColor" />
      {/* Halo rendered ONLY when size >= 32px (BP-FE-MIN-01) */}
      {showHalo && (
        <circle
          className="lab-brand-node-halo"
          cx="18.8"
          cy="12"
          r="3.8"
          stroke={sigColor}
          strokeWidth="0.8"
        />
      )}
      <circle cx="18.8" cy="12" r="3.1" fill={sigColor} />
    </svg>
  );
};
