/**
 * Pure BigInt exact base-10 admission reserve arithmetic (zero sim/ or viz/ imports).
 * Extracted from src/math.ts so CockpitView never transitively pulls learn-engine into `/`.
 */

export function parseExactBase10(value: number | string): {
  digits: bigint;
  exp10: number;
  neg: boolean;
} {
  const rawStr = typeof value === 'string' ? value.trim() : String(value);
  const neg = rawStr.startsWith('-');
  const unsigned = rawStr.replace(/^[+-]/, '');
  const [mantissa = '0', expPart] = unsigned.split(/[eE]/);
  const exp = expPart ? parseInt(expPart, 10) : 0;
  const [intStr = '0', fracStr = ''] = mantissa.split('.');
  const raw = (intStr + fracStr).replace(/^0+/, '') || '0';
  return {
    digits: BigInt(raw),
    exp10: exp - fracStr.length,
    neg: neg && raw !== '0',
  };
}

function toNonNegativeMicroCu(value: number | string): bigint {
  const num = typeof value === 'number' ? value : Number(value);
  if (!Number.isFinite(num) || num <= 0) return 0n;
  const parsed = parseExactBase10(value);
  if (parsed.neg || parsed.digits === 0n) return 0n;
  // Scale by 10^(6 + 1) to perform exact ROUND_HALF_UP to integer microCU (1 CU = 1,000,000 uCU)
  const shift = parsed.exp10 + 7;
  let scaledPlusOne: bigint;
  if (shift >= 0) {
    scaledPlusOne = parsed.digits * 10n ** BigInt(shift);
  } else {
    const drop = -shift;
    const denom = 10n ** BigInt(drop);
    scaledPlusOne = parsed.digits / denom;
  }
  const quotient = scaledPlusOne / 10n;
  const rem = scaledPlusOne % 10n;
  return rem >= 5n ? quotient + 1n : quotient;
}

/**
 * Computes exact microCU (1 CU = 1,000,000 uCU) admission reservation:
 * run budget Q_i (ROUND_HALF_UP) + release risk buffer G_i (CEILING).
 */
export function computeAdmissionReserveMicroCu(
  rateCuPerHour: number | string,
  durationMinutes: number,
  stopBufferSeconds = 90
): {
  run_budget_q_uc: number;
  stop_buffer_g_uc: number;
  total_admission_reserve_uc: number;
  total_admission_reserve_cu: number;
} {
  const rateUc = toNonNegativeMicroCu(rateCuPerHour);
  const mins = BigInt(
    Number.isFinite(durationMinutes) ? Math.max(0, Math.round(durationMinutes)) : 0
  );
  const bufSec = BigInt(
    Number.isFinite(stopBufferSeconds) ? Math.max(0, Math.round(stopBufferSeconds)) : 0
  );
  // Running budget Q_i: exact ROUND_HALF_UP ((rateUc * mins) / 60)
  const qNum = rateUc * mins;
  const run_budget_q_uc = Number((qNum * 2n + 60n) / 120n);
  // Stop buffer G_i: exact CEILING ((rateUc * bufSec) / 3600)
  const gNum = rateUc * bufSec;
  const stop_buffer_g_uc = gNum === 0n ? 0 : Number((gNum + 3599n) / 3600n);
  const total_admission_reserve_uc = run_budget_q_uc + stop_buffer_g_uc;
  return {
    run_budget_q_uc,
    stop_buffer_g_uc,
    total_admission_reserve_uc,
    total_admission_reserve_cu: total_admission_reserve_uc / 1_000_000,
  };
}
