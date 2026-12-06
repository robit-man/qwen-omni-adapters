import hashlib
import io
import json
import tarfile

import pytest

from qwen_omni_adapters import phosphor_assets
from qwen_omni_adapters.memory import MemoryPolicy
from qwen_omni_adapters.model_catalog import MODEL_BY_TAG
from qwen_omni_adapters.sophon_speech import normalize_phosphor_text


@pytest.mark.parametrize("cloned_default", (False, True))
def test_phosphor_bundle_uses_only_its_verified_local_layers(tmp_path, monkeypatch, cloned_default):
    speech = tmp_path / "speech"
    speech.mkdir()
    weights = b"test speech weights"
    (speech / "model.safetensors").write_bytes(weights)
    voice_path = speech / phosphor_assets.DEFAULT_VOICE_FILE
    voice_path.parent.mkdir()
    voice = b"three-reference default" if cloned_default else b"original default"
    voice_path.write_bytes(voice)
    voice_pin = (len(voice), hashlib.sha256(voice).hexdigest())
    monkeypatch.setattr(phosphor_assets, "CLONED_DEFAULT_VOICE", voice_pin)
    code = tmp_path / "source.tar.gz"
    entry = b"worker\\n"
    with tarfile.open(code, "w:gz") as archive:
        member = tarfile.TarInfo(
            f"sophon-realtime-{phosphor_assets.UPSTREAM_COMMIT}/sophon_expressive/talker220_server.py"
        )
        member.size = len(entry)
        archive.addfile(member, io.BytesIO(entry))
    monkeypatch.setattr(
        phosphor_assets, "SPEECH_FILES",
        {"model.safetensors": (len(weights), hashlib.sha256(weights).hexdigest()),
         phosphor_assets.DEFAULT_VOICE_FILE: voice_pin if not cloned_default else (0, "old-pin")},
    )
    monkeypatch.setattr(phosphor_assets, "ARCHIVE_SHA256", phosphor_assets.file_sha256(code))
    bundle = tmp_path / "phosphor.tar"
    phosphor_assets.pack_phosphor_layer(bundle, speech, code, cloned_default=cloned_default)
    receipt = phosphor_assets.verify_phosphor_layer(bundle)
    assert receipt["speech_files"][phosphor_assets.DEFAULT_VOICE_FILE]["sha256"] == voice_pin[1]
    dest, worker = phosphor_assets.prepare_phosphor(bundle, tmp_path / "components")
    assert (dest / "model.safetensors").read_bytes() == weights
    assert worker.read_bytes() == entry
    assert (dest / phosphor_assets.DEFAULT_VOICE_FILE).read_bytes() == voice
    assert json.loads(phosphor_assets.preview_descriptor())["schema"] == phosphor_assets.PHOSPHOR_LAYER_TYPE
    with tarfile.open(bundle, "a") as archive:
        archive.addfile(tarfile.TarInfo("unrecognized"))
    with pytest.raises(RuntimeError, match="inventory"):
        phosphor_assets.verify_phosphor_layer(bundle)


@pytest.mark.parametrize(
    ("text", "expected"),
    [("THE SKY IS BLUE ON A CLEAR DAY.", "The sky is blue on a clear day."), ("7.", "Seven."), ("NASA", "NASA")],
)
def test_phosphor_spoken_text_preparation(text, expected):
    assert normalize_phosphor_text(text) == expected


def test_phosphor_preview_applies_only_to_its_own_orin_profile(monkeypatch):
    from qwen_omni_adapters import memory

    monkeypatch.setattr(memory, "is_tegra", lambda: True)
    monkeypatch.setenv("OMNI_MODEL", phosphor_assets.PHOSPHOR_TAG)
    assert MODEL_BY_TAG[phosphor_assets.PHOSPHOR_TAG].max_context_tokens == 4096
    assert MemoryPolicy.from_environment().hard_floor_gib == 1.0
    monkeypatch.setenv("OMNI_MEMORY_HARD_FLOOR_GIB", "1.5")
    assert MemoryPolicy.from_environment().hard_floor_gib == 1.5
    monkeypatch.delenv("OMNI_MEMORY_HARD_FLOOR_GIB")
    monkeypatch.setenv("OMNI_MODEL", "robit/inkling-2-mini-omni:iq3-xs")
    assert MemoryPolicy.from_environment().hard_floor_gib == 2.0


def test_phosphor_private_voice_keeps_verified_speech_weights(tmp_path, monkeypatch):
    speech = tmp_path / "speech"
    layout = tmp_path / "private" / "layout"
    (layout / "voices").mkdir(parents=True)
    for name in ("base", "e2", "talker220"):
        (speech / name).mkdir(parents=True)
        (layout / name).symlink_to(speech / name, target_is_directory=True)
    voice = layout / "voices" / "chelsie.safetensors"
    voice.write_bytes(b"private voice fixture")
    manifest = {
        "schema": "robit.sophon-e2e-baked-voice-profile.v1",
        "original_voice_sha256": phosphor_assets.SPEECH_FILES["voices/chelsie.safetensors"][1],
        "original_decoder_sha256": phosphor_assets.SPEECH_FILES["e2/model.safetensors"][1],
        "baked_voice_sha256": phosphor_assets.file_sha256(voice),
    }
    (layout / "voice-profile.json").write_text(json.dumps(manifest), encoding="utf-8")
    monkeypatch.delenv("OMNI_PHOSPHOR_VOICE_DIR", raising=False)
    assert phosphor_assets.phosphor_voice_layout(speech) == speech
    monkeypatch.setenv("OMNI_PHOSPHOR_VOICE_DIR", str(layout))
    assert phosphor_assets.phosphor_voice_layout(speech) == layout
    voice.write_bytes(b"modified private voice fixture")
    with pytest.raises(RuntimeError, match="failed verification"):
        phosphor_assets.phosphor_voice_layout(speech)
