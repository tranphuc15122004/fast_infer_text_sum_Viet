"""Tests for GPT-OSS-20B Harmony messages rendering, config, and draft model assembly."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from transformers import PretrainedConfig

from Finetuning.config import load_run_config
from Finetuning.data import iter_messages_records, render_messages_example
from Finetuning.model import DFlashDraftModel
from Finetuning.prepare_data import iter_summary_examples
from Finetuning.run_logging import count_jsonl_records
from Finetuning.run_train import _make_draft_config


class _HarmonyFakeTokenizer:
    """Minimal deterministic tokenizer mimicking Harmony chat_template boundaries."""

    bos_token_id = 199998
    eos_token_id = 200002
    pad_token_id = 199999
    all_special_ids = [199998, 199999, 200002]

    def _encode_str(self, text: str) -> list[int]:
        return [10 + (ord(ch) % 100) for ch in text]

    def apply_chat_template(
        self,
        messages,
        *,
        tokenize: bool = True,
        add_generation_prompt: bool = False,
        return_dict: bool = False,
        **_kwargs,
    ):
        del return_dict
        parts: list[str] = ["<|startoftext|>"]
        for msg in messages:
            parts.append(f"<|start|>{msg['role']}<|message|>{msg['content']}<|end|>")
        if add_generation_prompt:
            parts.append("<|start|>assistant")
        rendered = "".join(parts)
        if not tokenize:
            return rendered
        ids = self._encode_str(rendered)
        if not add_generation_prompt and messages and messages[-1]["role"] == "assistant":
            ids.append(self.eos_token_id)
        return ids


def test_render_messages_example_preserves_harmony_boundary() -> None:
    tok = _HarmonyFakeTokenizer()
    messages = [
        {"role": "system", "content": "Bạn là trợ lý tóm tắt."},
        {"role": "user", "content": "Văn bản mẫu."},
        {
            "role": "assistant",
            "content": "<|channel|>final<|message|><think>\nPhân tích\n</think>\nTóm tắt.",
        },
    ]
    prefix_len = len(tok.apply_chat_template(messages[:-1], add_generation_prompt=True))
    full_len = len(tok.apply_chat_template(messages, add_generation_prompt=False))

    rendered = render_messages_example(messages, tok, max_length=512, chat_template="harmony")
    assert rendered["input_ids"].shape == (full_len,)
    assert rendered["loss_mask"].shape == (full_len,)
    assert torch.all(rendered["loss_mask"][:prefix_len] == 0.0)
    assert torch.all(rendered["loss_mask"][prefix_len:-1] == 1.0)
    assert rendered["loss_mask"][-1] == 0.0


def test_render_messages_example_rejects_prompt_longer_than_max_length() -> None:
    tok = _HarmonyFakeTokenizer()
    messages = [
        {"role": "user", "content": "A" * 100},
        {"role": "assistant", "content": "OK"},
    ]
    with pytest.raises(ValueError, match="two consecutive supervised tokens"):
        render_messages_example(messages, tok, max_length=32, chat_template="harmony")


def test_iter_summary_examples_supports_messages_jsonl(tmp_path: Path) -> None:
    tok = _HarmonyFakeTokenizer()
    jsonl_path = tmp_path / "harmony.jsonl"
    row = {
        "id": "sample-0",
        "messages": [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "doc"},
            {"role": "assistant", "content": "<|channel|>final<|message|>sum"},
        ],
    }
    jsonl_path.write_text(json.dumps(row, ensure_ascii=False) + "\n", encoding="utf-8")

    records = list(iter_messages_records(jsonl_path))
    assert len(records) == 1
    assert records[0][0] == "sample-0"

    examples = list(
        iter_summary_examples(
            jsonl_path,
            tok,
            max_length=512,
            chat_template="harmony",
        )
    )
    assert len(examples) == 1
    assert examples[0]["id"] == "sample-0"
    assert examples[0]["loss_mask"].sum() > 0


def test_parquet_messages_roundtrip_if_available(tmp_path: Path) -> None:
    pd = pytest.importorskip("pandas")
    pytest.importorskip("pyarrow")
    tok = _HarmonyFakeTokenizer()
    pq_path = tmp_path / "sft_train.parquet"
    df = pd.DataFrame(
        [
            {
                "messages": json.dumps(
                    [
                        {"role": "system", "content": "sys"},
                        {"role": "user", "content": "doc"},
                        {"role": "assistant", "content": "<|channel|>final<|message|>sum"},
                    ],
                    ensure_ascii=False,
                )
            }
        ]
    )
    df.to_parquet(pq_path, index=False)

    assert count_jsonl_records(pq_path) == 1
    examples = list(
        iter_summary_examples(pq_path, tok, max_length=512, chat_template="harmony")
    )
    assert len(examples) == 1
    assert examples[0]["id"] == "sft_train-0"


def test_gpt_oss_20b_config_and_draft_model_build() -> None:
    repo_root = Path(__file__).resolve().parents[3]
    cfg = load_run_config(repo_root / "src/Finetuning/configs/gpt_oss_20b.yaml")
    assert cfg.model.mask_token_id == 199999
    assert cfg.data.chat_template == "harmony"
    assert cfg.data.max_length == 8192

    # Tiny MoE-style GptOss target config (no dense intermediate_size)
    target_cfg = PretrainedConfig(
        architectures=["GptOssForCausalLM"],
        model_type="gpt_oss",
        vocab_size=256,
        hidden_size=64,
        moe_intermediate_size=128,
        num_hidden_layers=6,
        num_attention_heads=8,
        num_key_value_heads=2,
        head_dim=8,
        rms_norm_eps=1e-5,
    )
    small_run_cfg = SimpleNamespace(
        model=SimpleNamespace(
            num_draft_layers=2,
            draft_intermediate_size=128,
            layer_types=None,
            block_size=16,
        ),
        training=SimpleNamespace(attention_backend="eager"),
    )
    draft_cfg = _make_draft_config(
        target_cfg,
        small_run_cfg,  # type: ignore[arg-type]
        target_layer_ids=[1, 4],
        mask_token_id=199,
    )
    draft = DFlashDraftModel(draft_cfg)
    assert draft.fc.in_features == 128
    assert draft.mask_token_id == 199
