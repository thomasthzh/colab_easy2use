import React from 'react';

export interface LabEmptyStateProps {
  icon?: React.ReactNode;
  title: string;
  description?: string;
  action?: React.ReactNode;
  className?: string;
}

/**
 * Lazy-route-only Swiss Lab empty state panel (never imported in initial `/` entry).
 */
export const LabEmptyState: React.FC<LabEmptyStateProps> = ({
  icon,
  title,
  description,
  action,
  className = '',
}) => (
  <div className={`p-8 text-center flex flex-col items-center justify-center gap-2.5 ${className}`}>
    {icon && <div className="text-lab-muted">{icon}</div>}
    <div className="text-xs font-medium text-lab-primary">{title}</div>
    {description && <p className="text-xs text-lab-muted max-w-md">{description}</p>}
    {action && <div className="pt-1">{action}</div>}
  </div>
);
