import React from 'react';
import { ArrowRight } from 'lucide-react';
import type { LoraTargetModule, QuantMethod } from '../../types';
import type { VramWorkloadMode } from '../../sim/vramEngine';

export interface LearnCfg {
  modelId: string;
  rank: number;
  alpha: number;
  rsLora: boolean;
  mods: LoraTargetModule[];
  quant: QuantMethod;
  mode: VramWorkloadMode;
  seqLen: number;
  batchSize: number;
}

export const tx = (zh: boolean, z: string, e: string) => (zh ? z : e);

export const LabBadge: React.FC<{
  tone?: 'neutral' | 'sim' | 'live' | 'warn' | 'danger' | 'notice';
  mono?: boolean;
  className?: string;
  children: React.ReactNode;
}> = ({ tone = 'neutral', mono, className = '', children }) => (
  <span className={`lab-badge lab-badge-${tone}${mono ? ' lab-mono' : ''}${className ? ` ${className}` : ''}`}>
    {children}
  </span>
);

export const LabBtn = React.forwardRef<
  HTMLButtonElement,
  React.ButtonHTMLAttributes<HTMLButtonElement> & { v?: 'p' | 's' | 'g'; active?: boolean; mono?: boolean }
>(({ v = 's', active, mono, className = '', ...rest }, ref) => {
  const k = active !== undefined ? (active ? 'primary' : 'secondary') : v === 'p' ? 'primary' : v === 'g' ? 'ghost' : 'secondary';
  return <button ref={ref} type="button" className={`lab-btn lab-btn-sm ${mono ? 'lab-mono ' : ''}lab-btn-${k} ${className}`} {...rest} />;
});

export const LabRow: React.FC<{ children: React.ReactNode; className?: string }> = ({ children, className = '' }) => (
  <div className={`flex flex-wrap items-center justify-between gap-2 ${className}`}>{children}</div>
);

export const LabPanelHead: React.FC<{ title: string; sub?: string; monoSub?: boolean; right?: React.ReactNode }> = ({ title, sub, monoSub, right }) => (
  <LabRow>
    <div>
      <h2 className="text-base font-semibold text-lab-primary">{title}</h2>
      {sub && <p className={`text-xs mt-0.5 text-lab-muted ${monoSub ? 'lab-mono' : ''}`}>{sub}</p>}
    </div>
    {right}
  </LabRow>
);

export const KpiTile: React.FC<{ label: string; value: React.ReactNode; sub?: string; valCls?: string }> = ({ label, value, sub, valCls = 'text-lab-primary' }) => (
  <div>
    <div className="text-xs text-lab-muted">{label}</div>
    <div className={`font-semibold lab-tabular ${sub ? 'text-lg' : 'text-base'} ${valCls}`}>{value}</div>
    {sub && <div className="text-xs lab-mono text-lab-muted">{sub}</div>}
  </div>
);

export const LabSlider: React.FC<{
  id: string; label: string; readout?: React.ReactNode; min: number; max: number; step: number; value: number;
  onChange: (v: number) => void; disabled?: boolean; highlight?: boolean; extraRight?: React.ReactNode; chips?: readonly number[]; chipPrefix?: string;
}> = ({ id, label, readout, min, max, step, value, onChange, disabled, highlight, extraRight, chips, chipPrefix = '' }) => (
  <div className={highlight ? 'lab-alert-sim rounded-[6px] p-2 border' : highlight === false ? 'p-2' : undefined}>
    <div className="flex justify-between items-center text-xs mb-1">
      <label htmlFor={id} className="text-lab-secondary">{label}</label>
      <div className="flex items-center gap-2">
        {readout !== undefined && <span className="lab-mono font-semibold text-lab-primary">{readout}</span>}
        {extraRight}
      </div>
    </div>
    <input id={id} type="range" className="lab-range" min={min} max={max} step={step} disabled={disabled} value={value} onChange={(e) => onChange(Number(e.target.value))} />
    {chips && (
      <div className="flex flex-wrap gap-1.5 mt-1">
        {chips.map((v) => (
          <button key={v} type="button" className="lab-badge lab-badge-neutral lab-mono cursor-pointer" style={{ borderColor: value === v ? 'var(--accent-primary)' : undefined }} onClick={() => onChange(v)}>
            {chipPrefix}{v}
          </button>
        ))}
      </div>
    )}
  </div>
);

export const LabTable: React.FC<{ headers: string[]; children: React.ReactNode }> = ({ headers, children }) => (
  <div className="overflow-x-auto border-t pt-2">
    <table className="w-full text-left text-xs border-collapse">
      <thead>
        <tr className="border-b text-lab-muted">
          {headers.map((h) => <th key={h} className="py-2 pr-3 font-medium">{h}</th>)}
        </tr>
      </thead>
      <tbody>{children}</tbody>
    </table>
  </div>
);

export const LabHandoffBar: React.FC<{
  zh: boolean; summary: string; mono?: boolean; toolsLabel?: string; queueLabel?: string; disabled?: boolean;
  onEmit: (target: 'queue' | 'tools') => void;
}> = ({ zh, summary, mono = true, toolsLabel, queueLabel, disabled, onEmit }) => (
  <div className="lab-panel p-4 flex flex-wrap items-center justify-between gap-3">
    <div className={`text-xs text-lab-secondary ${mono ? 'lab-mono' : ''}`}>{summary}</div>
    <div className="flex flex-wrap gap-2">
      <LabBtn disabled={disabled} onClick={() => onEmit('tools')}>{toolsLabel ?? tx(zh, '发送至工具', 'Send to Tools')}</LabBtn>
      <LabBtn v="p" disabled={disabled} onClick={() => onEmit('queue')}>
        {queueLabel ?? tx(zh, '编译至队列 (0 CU)', 'Compile to Queue (0 CU)')}
        <ArrowRight className="h-4 w-4" />
      </LabBtn>
    </div>
  </div>
);
