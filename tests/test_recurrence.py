from __future__ import annotations

from pathlib import Path

import pytest
from gguf import GGUFWriter

from qwen_omni_adapters.recurrence import command_loop_override, configured_loop_args


def fixture_gguf(path: Path, architecture: str, *, varying: bool = False) -> Path:
    writer = GGUFWriter(path, architecture)
    writer.add_uint32(f"{architecture}.block_count", 24)
    writer.add_uint32(f"{architecture}.loop.start", 6)
    writer.add_uint32(f"{architecture}.loop.end", 18)
    writer.add_bool(f"{architecture}.loop.varying", varying)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.close()
    return path


def test_override_uses_checkpoint_architecture_and_slot_capacity(tmp_path: Path, monkeypatch) -> None:
    inkling = fixture_gguf(tmp_path / "inkling.gguf", "inkling2_loop")
    other = fixture_gguf(tmp_path / "other.gguf", "qwen35")
    monkeypatch.setenv("OMNI_INKLING_NUM_LOOPS", "8")
    assert command_loop_override(["llama-server", *configured_loop_args(inkling)]) == 8
    with pytest.raises(ValueError, match="requires an Inkling"):
        configured_loop_args(other)
    for invalid in ("1", "42"):
        monkeypatch.setenv("OMNI_INKLING_NUM_LOOPS", invalid)
        with pytest.raises(ValueError, match=r"\[2, 41\]"):
            configured_loop_args(inkling)
    monkeypatch.setenv("OMNI_INKLING_NUM_LOOPS", "2.5")
    with pytest.raises(ValueError, match="positive integer"):
        configured_loop_args(inkling)


def test_varying_checkpoint_accepts_one_pass_and_unset_leaves_defaults(tmp_path: Path, monkeypatch) -> None:
    model = fixture_gguf(tmp_path / "varying.gguf", "inkling2_loop", varying=True)
    monkeypatch.setenv("OMNI_INKLING_NUM_LOOPS", "1")
    assert command_loop_override(configured_loop_args(model)) == 1
    monkeypatch.delenv("OMNI_INKLING_NUM_LOOPS")
    assert configured_loop_args(tmp_path / "missing.gguf") == []
