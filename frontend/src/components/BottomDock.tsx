import React from 'react';
import { Cpu, GraduationCap, LayoutGrid, OctagonAlert } from 'lucide-react';
import type { RoutePath } from '../types';

export interface BottomDockProps {
  route: RoutePath;
  canStopAll: boolean;
  hasActiveGpu?: boolean;
  moreBadgeCount?: number;
  onNavigate: (path: RoutePath) => void;
  onOpenMore: () => void;
  onOpenEmergency: () => void;
  labels: {
    cockpit: string;
    learn: string;
    more: string;
    stopAll: string;
  };
  ariaLabels?: {
    cockpit?: string;
    learn?: string;
    more?: string;
    stopAll?: string;
  };
}

/**
 * Mobile 56px BottomDock (BP-FE-MAJ-01):
 * - repeat(4, minmax(0,1fr)) for authorized admins (76px/slot @ 320px, 93.5px/slot @ 390px)
 * - repeat(3, minmax(0,1fr)) for non-admin users
 * - 56px height excluding safe-area-inset-bottom
 * - Every slot strictly >= 44x44 CSS px
 * - Compact bilingual labels with full aria-label names; More badge overlays without consuming label width
 */
export const BottomDock: React.FC<BottomDockProps> = ({
  route,
  canStopAll,
  hasActiveGpu = false,
  moreBadgeCount = 0,
  onNavigate,
  onOpenMore,
  onOpenEmergency,
  labels,
  ariaLabels,
}) => {
  const isMoreActive =
    route === '/tools' || route === '/queue' || route === '/analytics' || route === '/admin';

  return (
    <nav
      aria-label="Mobile navigation"
      data-testid="bottom-dock"
      style={{
        height: 'calc(var(--dock-h, 56px) + env(safe-area-inset-bottom, 0px))',
        paddingBottom: 'env(safe-area-inset-bottom, 0px)',
        zIndex: 'var(--z-dock, 35)',
        backgroundColor: 'var(--bg-surface)',
        borderTop: '1px solid var(--border-default)',
        gridTemplateColumns: canStopAll
          ? 'repeat(4, minmax(0, 1fr))'
          : 'repeat(3, minmax(0, 1fr))',
      }}
      className="fixed bottom-0 inset-x-0 md:hidden grid items-center px-2"
    >
      <button
        type="button"
        onClick={() => onNavigate('/')}
        aria-current={route === '/' ? 'page' : undefined}
        aria-label={ariaLabels?.cockpit ?? labels.cockpit}
        data-testid="dock-cockpit"
        className={`relative min-h-11 min-w-11 w-full flex flex-col items-center justify-center gap-0.5 rounded-md text-[11px] leading-none font-medium whitespace-nowrap ${
          route === '/' ? 'text-lab-primary' : 'text-lab-muted'
        }`}
      >
        {route === '/' && (
          <span
            aria-hidden="true"
            className="absolute inset-x-3 top-0 h-[2px] rounded-full"
            style={{ backgroundColor: 'var(--accent-primary)' }}
          />
        )}
        <Cpu className="w-4 h-4 shrink-0" aria-hidden="true" />
        <span>{labels.cockpit}</span>
      </button>

      <button
        type="button"
        onClick={() => onNavigate('/learn')}
        aria-current={route === '/learn' ? 'page' : undefined}
        aria-label={ariaLabels?.learn ?? labels.learn}
        data-testid="dock-learn"
        className={`relative min-h-11 min-w-11 w-full flex flex-col items-center justify-center gap-0.5 rounded-md text-[11px] leading-none font-medium whitespace-nowrap ${
          route === '/learn' ? 'text-sig-sim' : 'text-lab-muted'
        }`}
      >
        {route === '/learn' && (
          <span
            aria-hidden="true"
            className="absolute inset-x-3 top-0 h-[2px] rounded-full"
            style={{ backgroundColor: 'var(--sig-sim)' }}
          />
        )}
        <GraduationCap className="w-4 h-4 shrink-0" aria-hidden="true" />
        <span>{labels.learn}</span>
      </button>

      <button
        type="button"
        onClick={onOpenMore}
        aria-label={ariaLabels?.more ?? labels.more}
        data-testid="dock-more"
        className={`relative min-h-11 min-w-11 w-full flex flex-col items-center justify-center gap-0.5 rounded-md text-[11px] leading-none font-medium whitespace-nowrap ${
          isMoreActive ? 'text-lab-primary' : 'text-lab-muted'
        }`}
      >
        {isMoreActive && (
          <span
            aria-hidden="true"
            className="absolute inset-x-3 top-0 h-[2px] rounded-full"
            style={{ backgroundColor: 'var(--accent-primary)' }}
          />
        )}
        <LayoutGrid className="w-4 h-4 shrink-0" aria-hidden="true" />
        <span>{labels.more}</span>
        {moreBadgeCount > 0 && (
          <span
            aria-hidden="true"
            data-testid="dock-more-badge"
            className="absolute top-1 right-2 min-w-[16px] h-[16px] px-1 rounded-full text-[10px] font-semibold flex items-center justify-center leading-none pointer-events-none"
            style={{
              backgroundColor: 'var(--sig-notice)',
              color: 'var(--cta-fg)',
            }}
          >
            {moreBadgeCount > 9 ? '9+' : moreBadgeCount}
          </span>
        )}
      </button>

      {canStopAll && (
        <button
          type="button"
          onClick={onOpenEmergency}
          aria-label={ariaLabels?.stopAll ?? labels.stopAll}
          data-testid="dock-stop-all"
          className="relative min-h-11 min-w-11 w-full flex flex-col items-center justify-center gap-0.5 rounded-md text-[11px] leading-none font-medium whitespace-nowrap"
          style={{
            color: hasActiveGpu ? 'var(--ink-danger)' : 'var(--text-secondary)',
          }}
        >
          <OctagonAlert
            className="w-4 h-4 shrink-0"
            style={{ color: 'var(--sig-danger)' }}
            aria-hidden="true"
          />
          <span>{labels.stopAll}</span>
        </button>
      )}
    </nav>
  );
};
