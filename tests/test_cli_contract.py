"""CLI diagnostic contract (10 codes), >70KB chunked reader, strict Decimal parser & ExperimentSpec tests (P2-02 / G1 / G2).

Directly invokes production `EvidenceClassifier`, `ProtocolParser`, `ProcessRunner`,
`parse_cli_usage_output`, `parse_cli_sessions_output`, and `CliColabProvider`.
"""

from __future__ import annotations

import asyncio
from decimal import Decimal
from typing import get_args

import pytest

from colab_easy2use.api.schemas import (
    ApiErrorBody,
    CANONICAL_DIAG_CODES,
    DiagCode,
    DiagnosticErrorEnvelope,
    ExperimentSpec,
    LaunchQuote,
    OperationResponse,
)
from colab_easy2use.providers.base import (
    AllocationOutcomeUnknownError,
    AuthError,
    CapacityError,
    ConfigError,
    MalformedUsageError,
    NotFoundError,
    ProviderError,
    ProviderTimeoutError,
    QuotaExceededError,
    RateLimitError,
    TerminationError,
)
from colab_easy2use.providers.cli import (
    CliColabProvider,
    EvidenceClassifier,
    ProcessRunner,
    ProtocolParser,
    parse_cli_sessions_output,
    parse_cli_usage_output,
)

EXPECTED_10_DIAG_CODES: frozenset[str] = frozenset(
    {
        "auth_error",
        "capacity_exhausted",
        "provider_unavailable",
        "allocation_outcome_unknown",
        "quota_exceeded",
        "config_error",
        "not_found",
        "malformed_usage",
        "malformed_inventory",
        "timeout_error",
    }
)


def test_ten_canonical_diag_codes_and_three_part_envelope() -> None:
    """All 10 canonical CLI diagnostic codes exist in schemas.py and validate 3-part envelopes."""
    assert set(CANONICAL_DIAG_CODES) == EXPECTED_10_DIAG_CODES
    assert set(get_args(DiagCode)) == EXPECTED_10_DIAG_CODES

    for code in sorted(EXPECTED_10_DIAG_CODES):
        impact = "uncertain_allocation" if code == "allocation_outcome_unknown" else "none"
        env = DiagnosticErrorEnvelope(
            error=ApiErrorBody(
                code=code,
                message=f"Structured diagnostic for {code}",
            ),
            diag_code=code,  # type: ignore[arg-type]
            billing_impact=impact,  # type: ignore[arg-type]
            remediation="Follow docs/RUNBOOK.md checklist before retrying.",
            operation_id="op-test-001",
            request_id="req-test-001",
        )
        assert env.diag_code == code
        assert env.error.diag_code == code
        assert env.remediation
        assert "Traceback" not in env.error.message


def test_production_evidence_classifier_priority_and_codes() -> None:
    """Production EvidenceClassifier prioritizes allocation_outcome_unknown over 503 and classifies all core errors."""
    # 1) Ambiguous / timed-out / dispatched allocate MUST classify as AllocationOutcomeUnknownError even if stderr mentions 503
    err_ambig = EvidenceClassifier.classify(
        1, "", "HTTP 503 Service Unavailable; connection reset during allocation", action="allocate", timed_out=True
    )
    assert isinstance(err_ambig, AllocationOutcomeUnknownError)

    err_dispatched = EvidenceClassifier.classify(
        137, "", "", action="allocate", dispatched=True
    )
    assert isinstance(err_dispatched, AllocationOutcomeUnknownError)

    # 2) Non-allocate timeout -> ProviderTimeoutError
    err_to = EvidenceClassifier.classify(124, "", "request timed out", action="usage", timed_out=True)
    assert isinstance(err_to, ProviderTimeoutError)

    # 3) Explicit CLI usage error -> ConfigError
    err_cfg = EvidenceClassifier.classify(2, "", "Error: No such option: --bad-flag", action="allocate")
    assert isinstance(err_cfg, ConfigError)

    # 4) Explicit 401/403 -> AuthError (0 retries)
    err_auth = EvidenceClassifier.classify(1, "", "HTTP 401 Unauthorized: token expired", action="allocate")
    assert isinstance(err_auth, AuthError)

    # 5) Explicit 429 -> RateLimitError
    err_rl = EvidenceClassifier.classify(1, "", "HTTP 429 Too Many Requests", action="usage")
    assert isinstance(err_rl, RateLimitError)

    # 6) Clean 503 capacity refusal (pre-dispatch) -> CapacityError
    err_cap = EvidenceClassifier.classify(1, "", "HTTP 503 cannot connect to gpu", action="allocate", dispatched=False)
    assert isinstance(err_cap, CapacityError)

    # 7) Explicit quota exhausted -> QuotaExceededError
    err_q = EvidenceClassifier.classify(1, "", "insufficient compute units", action="allocate", dispatched=False)
    assert isinstance(err_q, QuotaExceededError)

    # 8) 404 / session not found -> NotFoundError
    err_nf = EvidenceClassifier.classify(1, "", "session not found", action="status")
    assert isinstance(err_nf, NotFoundError)

    # 9) Unrecognized error on terminate -> TerminationError
    err_term = EvidenceClassifier.classify(1, "", "unexpected transport failure", action="terminate")
    assert isinstance(err_term, TerminationError)


async def test_chunked_reader_handles_over_70kb_single_line_without_limit_overrun() -> None:
    """Production ProcessRunner.read_stream_chunked handles >70 KiB single lines without LimitOverrunError."""
    payload = ("A" * 80_000) + "\n" + ("B" * 72_000) + "\n"
    reader = asyncio.StreamReader(limit=65_536)
    reader.feed_data(payload.encode("utf-8"))
    reader.feed_eof()

    lines = await ProcessRunner.read_stream_chunked(reader, chunk_size=16_384)
    assert len(lines) == 2
    assert len(lines[0]) == 80_000
    assert len(lines[1]) == 72_000


@pytest.mark.parametrize(
    "valid_raw,expected",
    [
        ("0", Decimal("0")),
        ("0.00", Decimal("0.00")),
        ("1000.00", Decimal("1000.00")),
        ("123.456789", Decimal("123.456789")),
        ("  42.5  ", Decimal("42.5")),
    ],
)
def test_strict_decimal_balance_parser_accepts_valid_values(
    valid_raw: str, expected: Decimal
) -> None:
    assert ProtocolParser.parse_decimal_balance(valid_raw) == expected


@pytest.mark.parametrize(
    "bad_raw",
    [
        True,
        False,
        None,
        "",
        "   ",
        "NaN",
        "nan",
        "Infinity",
        "-Infinity",
        "-1.00",
        "1,000.00",
        "100.00 CU",
        "100.00\n200.00",
        "null",
        "undefined",
        "{}",
    ],
)
def test_strict_decimal_balance_parser_rejects_malformed_mutations(bad_raw: object) -> None:
    with pytest.raises(MalformedUsageError):
        ProtocolParser.parse_decimal_balance(bad_raw)


def test_production_cli_usage_and_sessions_parsers_and_provider_env(make_settings) -> None:
    """Exercise production parse_cli_usage_output, parse_cli_sessions_output (0.8.1 grammar), and CliColabProvider."""
    usage = parse_cli_usage_output('{"balance": "1000.00", "rate_per_hour": "1.60", "active_assignments": 1}')
    assert usage.balance == pytest.approx(1000.0, abs=1e-4)
    assert usage.rate_per_hour == pytest.approx(1.60, abs=1e-4)
    assert usage.active_assignments == 1

    with pytest.raises(MalformedUsageError):
        parse_cli_usage_output("Current balance: 1,000.00 CU")

    # google-colab-cli 0.8.1 structured session line
    sessions = parse_cli_sessions_output(
        "[main] m-s-abc123456 | Hardware: L4 | Shape: Standard | Variant: GPU | Status: IDLE\n"
    )
    assert len(sessions) == 1
    assert sessions[0].provider_id == "m-s-abc123456"
    assert sessions[0].name == "main"
    assert sessions[0].accelerator == "L4"

    # Malformed separator-only inventory MUST fail closed with malformed_inventory
    with pytest.raises(ProviderError) as exc_info:
        parse_cli_sessions_output("---------------------\n")
    assert exc_info.value.code == "malformed_inventory"

    # Verify CliColabProvider instantiates cleanly and strips non-allowlisted secrets from subprocess env
    provider = CliColabProvider(make_settings())
    assert provider is not None
    if hasattr(provider, "_build_env"):
        env = provider._build_env()
        assert "COLAB_AUTH_TOKEN" not in env
        assert "COLAB_SESSION_SECRET" not in env


def test_operation_response_honesty_invariant_and_launch_quote_math() -> None:
    """CLEANUP_PENDING MUST NOT claim billing_may_continue=False or all_confirmed_stopped=True (P0-05)."""
    with pytest.raises(ValueError):
        OperationResponse(
            operation_id="op-bad-1",
            op_type="stop",
            status="CLEANUP_PENDING",
            all_confirmed_stopped=False,
            billing_may_continue=False,
        )

    with pytest.raises(ValueError):
        OperationResponse(
            operation_id="op-bad-2",
            op_type="stop",
            status="CLEANUP_PENDING",
            all_confirmed_stopped=True,
            billing_may_continue=True,
        )

    honest_pending = OperationResponse(
        operation_id="op-ok-1",
        op_type="stop",
        status="CLEANUP_PENDING",
        all_confirmed_stopped=False,
        billing_may_continue=True,
    )
    assert honest_pending.billing_may_continue is True

    # LaunchQuote exact microCU arithmetic & stop_buffer_is_guarantee=False
    quote = LaunchQuote(
        accelerator="L4",
        rate_per_hour=1.60,
        duration_minutes=15,
        run_budget_cu=0.40,
        run_budget_uc=400_000,
        stop_buffer_cu=0.04,
        stop_buffer_uc=40_000,
        total_reserved_uc=440_000,
        fallback_mode="strict_non_increasing",
    )
    assert quote.stop_buffer_is_guarantee is False
    assert quote.run_budget_uc + quote.stop_buffer_uc == quote.total_reserved_uc
    assert quote.total_reserved_cu == pytest.approx(0.44, abs=1e-6)

    # Full ExperimentSpec hyperparams round-trip contract
    spec = ExperimentSpec(
        model_id="Qwen/Qwen2.5-7B-Instruct",
        task_type="lora_finetune",
        lora_rank=32,
        lora_alpha=64.0,
        rs_lora=True,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        quant="nf4",
        seq_len=4096,
        batch_size=4,
        dataset_id="ds_001",
        dataset_sha256="a" * 64,
    )
    dumped = spec.model_dump()
    restored = ExperimentSpec(**dumped)
    assert restored == spec
    assert restored.lora_rank == 32
    assert restored.rs_lora is True
