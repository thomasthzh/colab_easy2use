/**
 * Frozen Wave 0 Typed i18n Namespace Contracts (Blueprint Section 6.1).
 *
 * Enforces:
 * - Zero ZH/EN key drift via `satisfies Record<I18nKey, string>`
 * - Compile-time `{param}` placeholder parity across locales
 * - Lazy single-locale loading so the inactive locale contributes 0 B on initial `/`
 */

import type { Lang } from '../types';

export type I18nNamespace = 'shell' | 'cockpit' | 'quota' | 'admin' | 'lab' | 'err';

/** Extract `{param}` placeholder names from a template string literal. */
export type ExtractTemplateParams<S extends string> =
  S extends `${string}{${infer Param}}${infer Rest}`
    ? Param | ExtractTemplateParams<Rest>
    : never;

export type ParamMapFor<S extends string> = [ExtractTemplateParams<S>] extends [never]
  ? Record<string, never> | undefined
  : Record<ExtractTemplateParams<S>, string | number>;

/* =========================================================================
 * Namespace: quota.* (Personal Windowed Quota, Headroom H(u), Receipt Breakdown)
 * ========================================================================= */
export interface QuotaMessages {
  'quota.planLabel': string;
  'quota.learnerZeroCuBadge': string;
  'quota.computeDisabledTitle': string;
  'quota.computeDisabledHint': string;
  'quota.dailyWindowLabel': string;
  'quota.periodWindowLabel': string;
  'quota.sessionCapLabel': string;
  'quota.reservedLabel': string;
  'quota.availableHeadroomLabel': string;
  'quota.allowedGpusLabel': string;
  'quota.expiresAtLabel': string;
  'quota.noExpiryLabel': string;
  'quota.receiptRunBudget': string;
  'quota.receiptStopBuffer': string;
  'quota.receiptStopBufferNote': string;
  'quota.receiptTotalReserve': string;
  'quota.receiptDurationPreset': string;
  'quota.fallbackModeAStrict': string;
  'quota.fallbackModeBHigher': string;
  'quota.stayZeroCuBtn': string;
  'quota.usageSummary': string;
}

/* =========================================================================
 * Namespace: admin.* (Admin Fleet Console & Approval Notices — uses --sig-notice)
 * ========================================================================= */
export interface AdminMessages {
  'admin.navFleet': string;
  'admin.fleetTitle': string;
  'admin.fleetSubtitle': string;
  'admin.pendingApprovalsBadge': string;
  'admin.openPortalBtn': string;
  'admin.activeSlotsLabel': string;
  'admin.cleanupBacklogLabel': string;
  'admin.deploymentRoleLabel': string;
  'admin.paidStartsGateLabel': string;
  'admin.colOwner': string;
  'admin.colAccelerator': string;
  'admin.colPhase': string;
  'admin.colBurnAndCap': string;
  'admin.colActions': string;
  'admin.actionStopSession': string;
  'admin.actionPauseCompute': string;
  'admin.emptyFleet': string;
  'admin.confirmPauseOwnerTitle': string;
  'admin.confirmPauseOwnerDesc': string;
}

/* =========================================================================
 * Namespace: lab.* (4-Tab 0-CU Learning Studio & ExperimentSpec Compiler)
 * ========================================================================= */
export interface LabMessages {
  'lab.zeroCuAnchor': string;
  'lab.bgBillingBanner': string;
}

/* =========================================================================
 * Namespace: err.* (10 Canonical DiagCodes + OCC + Logout Verification)
 * ========================================================================= */
export interface ErrMessages {
  'err.auth_error': string;
  'err.capacity_exhausted': string;
  'err.provider_unavailable': string;
  'err.allocation_outcome_unknown': string;
  'err.quota_exceeded': string;
  'err.shared_capacity_unavailable': string;
  'err.config_error': string;
  'err.not_found': string;
  'err.malformed_usage': string;
  'err.malformed_inventory': string;
  'err.timeout_error': string;
  'err.precondition_required': string;
  'err.revision_conflict': string;
  'err.dataset_conflict': string;
  'err.idempotency_conflict': string;
  'err.stale_state_launch_locked': string;
  'err.operation_uncertain': string;
  'err.billingImpactPrefix': string;
  'err.remediationPrefix': string;
  'err.logoutStillAuthenticated': string;
  'err.logoutVerificationFailed': string;
}

/* =========================================================================
 * Namespace: shell.* & cockpit.* (Core Shell, Mobile Dock, Billing & Ops)
 * ========================================================================= */
export interface ShellMessages {
  'shell.appName': string;
  'shell.navCockpit': string;
  'shell.navLearn': string;
  'shell.navTools': string;
  'shell.navQueue': string;
  'shell.navAnalytics': string;
  'shell.navAdmin': string;
  'shell.dockCockpit': string;
  'shell.dockLearn': string;
  'shell.dockMore': string;
  'shell.dockStopAll': string;
  'shell.emergencyLockBannerTitle': string;
  'shell.emergencyLockDrainPending': string;
  'shell.emergencyLockDrainReady': string;
  'shell.emergencyLockUnlockBtn': string;
  'shell.liveBillingStopBtn': string;
  'shell.slideToStopPrompt': string;
  'shell.confirmStopBtn': string;
  'shell.sseLive': string;
  'shell.sseSuspect': string;
  'shell.sseReconnecting': string;
  'shell.ssePolling': string;
  'shell.themeDark': string;
  'shell.themeLight': string;
  'shell.logoutSubmitting': string;
  'shell.logoutVerifying': string;
  'shell.telemetryBarStopBtn': string;
}

export interface CockpitMessages {
  'cockpit.idleZeroBurn': string;
  'cockpit.previewAndStartBtn': string;
  'cockpit.stopCurrentBtn': string;
  'cockpit.operationPending': string;
  'cockpit.operationCleanupPending': string;
  'cockpit.operationVerifiedStopped': string;
  'cockpit.watchdogCountdown': string;
  'cockpit.hardCapCountdown': string;
  'cockpit.toolOpenPrimary': string;
  'cockpit.toolRedeployAction': string;
  'cockpit.artifactDownloadBtn': string;
}

export type I18nCatalog = ShellMessages &
  CockpitMessages &
  QuotaMessages &
  AdminMessages &
  LabMessages &
  ErrMessages;

export type I18nKey = keyof I18nCatalog;

export type I18nNamespaceMap = {
  shell: ShellMessages;
  cockpit: CockpitMessages;
  quota: QuotaMessages;
  admin: AdminMessages;
  lab: LabMessages;
  err: ErrMessages;
};

export type I18nLoader = (lang: Lang) => Promise<I18nCatalog>;

export function interpolateMessage(
  template: string,
  params?: Record<string, string | number>
): string {
  if (!params) return template;
  return template.replace(/\{([a-zA-Z0-9_]+)\}/g, (match, key: string) =>
    Object.prototype.hasOwnProperty.call(params, key) ? String(params[key]) : match
  );
}
