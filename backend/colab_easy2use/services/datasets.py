"""Visual Dataset Studio service: owner-scoped CRUD, OCC revision, immutable snapshots, strict JSONL validator."""

from __future__ import annotations

import hashlib
import json
from typing import Any

from ..db.repositories import Repositories
from .events import EventBus

VALID_DATASET_FORMATS: frozenset[str] = frozenset({"alpaca", "sharegpt", "jsonl"})

STARTER_ALPACA_ROWS: tuple[dict[str, str], ...] = (
    {
        "instruction": "Explain what LoRA (Low-Rank Adaptation) does during LLM fine-tuning in two clear sentences.",
        "input": "",
        "output": "LoRA freezes the pretrained model weights and injects trainable low-rank decomposition matrices (A and B) into target linear layers. This significantly lowers trainable parameters relative to the targeted layers while matching full fine-tuning quality on task adaptation.",
    },
    {
        "instruction": "Calculate the LoRA scaling factor given rank r and alpha.",
        "input": "r = 16, lora_alpha = 32",
        "output": "The LoRA scaling factor is lora_alpha / r = 32 / 16 = 2.0.",
    },
    {
        "instruction": "When should you prefer NF4 QLoRA over FP16 LoRA on a 16GB T4 GPU?",
        "input": "Model size: 7B parameters, sequence length: 2048",
        "output": "On a 16GB T4, FP16 weights alone require ~14 GB, leaving insufficient headroom for gradients and activations. NF4 QLoRA reduces base weights to ~4.1 GB so 7B fine-tuning fits comfortably with room for activations and optimizer states.",
    },
    {
        "instruction": "用通俗易懂的语言解释显存中的 KV Cache 是什么，为什么长上下文会显著增加显存占用？",
        "input": "",
        "output": "KV Cache 用来缓存自回归推理中已经计算过的历史 Token 的 Key 和 Value 向量，避免每生成一个新词都重算整段上下文。因为缓存体积与序列长度和批大小成正比，上下文越长，KV Cache 占用的显存就会线性增长。",
    },
    {
        "instruction": "Summarize the key difference between Alpaca and ShareGPT dataset formats.",
        "input": "",
        "output": "Alpaca uses single-turn objects with 'instruction', optional 'input', and 'output' fields, whereas ShareGPT stores multi-turn dialogues inside a 'conversations' array of {'from', 'value'} or {'role', 'content'} messages.",
    },
    {
        "instruction": "Recommend a GPU tier for running ComfyUI Flux image generation efficiently.",
        "input": "Budget-conscious single user",
        "output": "An NVIDIA L4 (24 GB VRAM, 1.60 CU/hr) offers a balanced cost and VRAM headroom for quantized Flux and SDXL workflows without triggering OOM errors.",
    },
    {
        "instruction": "Explain why gradient checkpointing saves VRAM during training.",
        "input": "",
        "output": "Gradient checkpointing discards intermediate layer activations during the forward pass and recomputes them on the fly during backpropagation, trading roughly 20-30% extra compute time for a major reduction in activation memory.",
    },
    {
        "instruction": "为什么在训练完成后需要自动释放云端 GPU 运行时？",
        "input": "使用按小时计费的 Colab Compute Units",
        "output": "只要云端 GPU 实例保持存活，即使显存和算力利用率为 0% 也会持续按小时消耗 Compute Units。训练队列清空后自动停机或启用双信号空闲看门狗可以避免不必要的算力浪费。",
    },
)


def _reject_non_finite(token: str) -> Any:
    raise ValueError(f"Non-standard JSON constant '{token}' is not allowed in strict JSONL.")


def _detect_duplicate_keys(line: str) -> tuple[Any, bool]:
    has_dup = False

    def _pairs_hook(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        nonlocal has_dup
        seen: set[str] = set()
        out: dict[str, Any] = {}
        for k, v in pairs:
            if k in seen:
                has_dup = True
            seen.add(k)
            out[k] = v
        return out

    obj = json.loads(
        line,
        parse_constant=_reject_non_finite,
        object_pairs_hook=_pairs_hook,
    )
    return obj, has_dup


def validate_dataset_content(fmt: str, content_text: str) -> dict[str, Any]:
    """Strictly validate JSONL / Alpaca / ShareGPT content line by line (rejecting NaN/Infinity & detecting duplicate keys)."""
    normalized_fmt = (fmt or "").strip().lower()
    if normalized_fmt not in VALID_DATASET_FORMATS:
        return {
            "valid": False,
            "format": normalized_fmt,
            "total_rows": 0,
            "valid_rows": 0,
            "invalid_rows": 0,
            "duplicate_key_lines": [],
            "errors": [
                {
                    "line": 1,
                    "message": f"Unsupported dataset format '{fmt}'. Expected one of: alpaca, sharegpt, jsonl.",
                }
            ],
            "sha256": hashlib.sha256((content_text or "").encode("utf-8")).hexdigest(),
            "size_bytes": len((content_text or "").encode("utf-8")),
        }

    raw_text = content_text or ""
    raw_bytes = raw_text.encode("utf-8")
    digest = hashlib.sha256(raw_bytes).hexdigest()

    if not raw_text.strip():
        return {
            "valid": False,
            "format": normalized_fmt,
            "total_rows": 0,
            "valid_rows": 0,
            "invalid_rows": 0,
            "duplicate_key_lines": [],
            "errors": [{"line": 1, "message": "Dataset content is empty."}],
            "sha256": digest,
            "size_bytes": len(raw_bytes),
        }

    lines = raw_text.splitlines()
    errors: list[dict[str, Any]] = []
    duplicate_key_lines: list[int] = []
    total_rows = 0
    valid_rows = 0

    for line_no, raw_line in enumerate(lines, start=1):
        stripped = raw_line.strip()
        if not stripped:
            continue
        total_rows += 1
        try:
            obj, has_dup = _detect_duplicate_keys(stripped)
        except (json.JSONDecodeError, ValueError) as exc:
            msg = (
                f"Invalid JSON syntax at col {exc.colno}: {exc.msg}"
                if isinstance(exc, json.JSONDecodeError)
                else str(exc)
            )
            errors.append({"line": line_no, "message": msg})
            continue

        if has_dup:
            duplicate_key_lines.append(line_no)

        if not isinstance(obj, dict):
            errors.append(
                {
                    "line": line_no,
                    "message": f"Expected a JSON object on line {line_no}, got {type(obj).__name__}.",
                }
            )
            continue

        line_error = _validate_row_schema(normalized_fmt, obj, line_no)
        if line_error is not None:
            errors.append({"line": line_no, "message": line_error})
        else:
            valid_rows += 1

    invalid_rows = total_rows - valid_rows
    return {
        "valid": len(errors) == 0 and valid_rows > 0,
        "format": normalized_fmt,
        "total_rows": total_rows,
        "valid_rows": valid_rows,
        "invalid_rows": invalid_rows,
        "duplicate_key_lines": duplicate_key_lines,
        "has_duplicate_keys": len(duplicate_key_lines) > 0,
        "errors": errors,
        "sha256": digest,
        "size_bytes": len(raw_bytes),
    }


def _validate_row_schema(fmt: str, obj: dict[str, Any], line_no: int) -> str | None:
    if fmt == "jsonl":
        if not obj:
            return f"Line {line_no}: JSON object cannot be empty."
        return None

    if fmt == "alpaca":
        instr = obj.get("instruction")
        output = obj.get("output")
        inp = obj.get("input", "")
        if not isinstance(instr, str) or not instr.strip():
            return f"Line {line_no}: Alpaca row requires a non-empty string 'instruction'."
        if not isinstance(output, str) or not output.strip():
            return f"Line {line_no}: Alpaca row requires a non-empty string 'output'."
        if inp is not None and not isinstance(inp, str):
            return f"Line {line_no}: Alpaca 'input' field must be a string."
        return None

    if fmt == "sharegpt":
        convs = obj.get("conversations")
        if not isinstance(convs, list) or len(convs) < 2:
            return f"Line {line_no}: ShareGPT row requires a 'conversations' array with at least 2 turns."
        for idx, turn in enumerate(convs):
            if not isinstance(turn, dict):
                return f"Line {line_no}: conversations[{idx}] must be an object."
            role = turn.get("from") if "from" in turn else turn.get("role")
            val = turn.get("value") if "value" in turn else turn.get("content")
            if not isinstance(role, str) or not role.strip():
                return f"Line {line_no}: conversations[{idx}] requires non-empty string 'from' or 'role'."
            if not isinstance(val, str) or not val.strip():
                return f"Line {line_no}: conversations[{idx}] requires non-empty string 'value' or 'content'."
        return None

    return f"Line {line_no}: Unsupported format '{fmt}'."


def starter_alpaca_jsonl() -> str:
    """Return a clean, valid starter Alpaca JSONL dataset."""
    return "\n".join(json.dumps(row, ensure_ascii=False) for row in STARTER_ALPACA_ROWS) + "\n"


class DatasetService:
    """Owner-scoped CRUD, OCC revision checking, and content-addressed snapshot binding."""

    def __init__(self, repos: Repositories, events: EventBus) -> None:
        self.repos = repos
        self.events = events

    def validate(self, fmt: str, content_text: str) -> dict[str, Any]:
        return validate_dataset_content(fmt, content_text)

    async def list_datasets(
        self, *, owner: str | None = None, limit: int = 100
    ) -> list[dict[str, Any]]:
        return await self.repos.datasets.list_all(limit=limit, owner=owner)

    async def get_dataset(self, dataset_id: str) -> dict[str, Any] | None:
        return await self.repos.datasets.get(dataset_id)

    async def create_dataset(
        self,
        *,
        name: str,
        fmt: str,
        content_text: str,
        owner: str = "local",
    ) -> dict[str, Any]:
        clean_name = (name or "").strip()
        if not clean_name:
            raise ValueError("Dataset name cannot be empty.")
        normalized_fmt = (fmt or "").strip().lower()
        if normalized_fmt not in VALID_DATASET_FORMATS:
            raise ValueError(
                f"Invalid dataset format '{fmt}'. Must be one of {sorted(VALID_DATASET_FORMATS)}."
            )

        report = validate_dataset_content(normalized_fmt, content_text)
        item = await self.repos.datasets.create(
            {
                "owner": owner,
                "name": clean_name,
                "format": normalized_fmt,
                "row_count": report["total_rows"],
                "valid_rows": report["valid_rows"],
                "invalid_rows": report["invalid_rows"],
                "size_bytes": report["size_bytes"],
                "sha256": report["sha256"],
                "content_text": content_text,
                "validation_errors": report["errors"],
            }
        )
        await self.events.publish(
            level="success" if report["valid"] else "warn",
            event_type="dataset.created",
            entity_id=item["id"],
            owner=owner,
            message=f"Saved dataset '{clean_name}' ({report['valid_rows']}/{report['total_rows']} valid rows)",
            payload={"sha256": report["sha256"], "valid": report["valid"], "owner": owner},
        )
        return item

    async def update_dataset(
        self,
        dataset_id: str,
        *,
        name: str | None = None,
        fmt: str | None = None,
        content_text: str | None = None,
        expected_revision: int | None = None,
        require_revision: bool = False,
        expected_updated_at: int | None = None,
        expected_sha256: str | None = None,
    ) -> dict[str, Any] | None:
        existing = await self.repos.datasets.get(dataset_id)
        if existing is None:
            return None

        target_name = existing["name"] if name is None else name.strip()
        if not target_name:
            raise ValueError("Dataset name cannot be empty.")
        target_fmt = existing["format"] if fmt is None else fmt.strip().lower()
        if target_fmt not in VALID_DATASET_FORMATS:
            raise ValueError(
                f"Invalid dataset format '{target_fmt}'. Must be one of {sorted(VALID_DATASET_FORMATS)}."
            )
        target_content = existing["content_text"] if content_text is None else content_text

        report = validate_dataset_content(target_fmt, target_content)
        updated = await self.repos.datasets.update(
            dataset_id,
            {
                "name": target_name,
                "format": target_fmt,
                "row_count": report["total_rows"],
                "valid_rows": report["valid_rows"],
                "invalid_rows": report["invalid_rows"],
                "size_bytes": report["size_bytes"],
                "sha256": report["sha256"],
                "content_text": target_content,
                "validation_errors": report["errors"],
            },
            expected_revision=expected_revision,
            require_revision=require_revision,
            expected_updated_at=expected_updated_at,
            expected_sha256=expected_sha256,
        )
        if updated is not None:
            owner = str(existing.get("owner") or "local")
            await self.events.publish(
                level="info",
                event_type="dataset.updated",
                entity_id=dataset_id,
                owner=owner,
                message=f"Updated dataset '{target_name}' ({report['valid_rows']}/{report['total_rows']} valid)",
                payload={
                    "sha256": report["sha256"],
                    "valid": report["valid"],
                    "revision": updated.get("revision"),
                    "owner": owner,
                },
            )
        return updated

    async def delete_dataset(
        self,
        dataset_id: str,
        *,
        expected_revision: int | None = None,
        require_revision: bool = False,
    ) -> bool:
        existing = await self.repos.datasets.get(dataset_id)
        deleted = await self.repos.datasets.delete(
            dataset_id,
            expected_revision=expected_revision,
            require_revision=require_revision,
        )
        if deleted:
            owner = str(existing.get("owner") or "local") if existing else None
            await self.events.publish(
                level="info",
                event_type="dataset.deleted",
                entity_id=dataset_id,
                owner=owner,
                message=f"Deleted dataset {dataset_id}",
            )
        return deleted

    async def create_starter_dataset(self, *, owner: str = "local") -> dict[str, Any]:
        """Seed or return a valid, non-empty Alpaca starter dataset owned by `owner`."""
        existing_items = await self.repos.datasets.list_all(limit=50, owner=owner)
        for item in existing_items:
            if (
                item["name"] == "starter_alpaca_lora.jsonl"
                and item["owner"] == owner
                and item["format"] == "alpaca"
                and int(item.get("valid_rows") or 0) > 0
                and int(item.get("invalid_rows") or 0) == 0
            ):
                return item
        return await self.create_dataset(
            name="starter_alpaca_lora.jsonl",
            fmt="alpaca",
            content_text=starter_alpaca_jsonl(),
            owner=owner,
        )
