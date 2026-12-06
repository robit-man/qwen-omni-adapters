"""Package and verify the managed Inkling–Phosphor preview."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import tarfile
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory

PHOSPHOR_TAG = "robit/phosphor:iq3-xxs-preview"
PHOSPHOR_LAYER_TYPE = "application/vnd.robit.ollama.omni.phosphor-preview.v1+tar"
SOPHON_SOURCE = "https://huggingface.co/adventists-ai/Sophon-Realtime-4B-E2E/resolve/a22679ad0017328835854d262e73679ef85b3429"
UPSTREAM_COMMIT = "2eddefbdee84fe32e4b27b8c1b67b5e3af0e68b6"
ARCHIVE_SHA256 = "7ff13079e52a34fd70a8d5f2e3d51c98ca04507dded1bb6b07d1721d23a232ba"
WEIGHT_SHA256 = "9b82cbecbe7a102160a2de099b4828da5c3046c30614272431cb13bea207b2f7"
PROJECTOR_SHA256 = "b385eca2c5612ac25069445110679dffc12f45160737e1115c65431bd6cf7c2c"
SPEECH_FILES = {
    "e2/config.json": (260, "131f49c60d20891cd98cac166b45be4e4ec5b4806459faac505b9017c25ff62c"),
    "e2/hift.safetensors": (83156276, "53d028ecf0f6b46da3c006f6a38f6ca3597eab71f32f1f6fcf730f2c9b0e8dc9"),
    "e2/model.safetensors": (3173884452, "f7cea4a8843b2c808dd26de962717eda37856dd764631f076aee832d44770872"),
    "talker220/config.json": (112, "1b3ea7e508b63fecbda6a44f25351a5231daf731a70799a439a218066952571d"),
    "talker220/embed.safetensors": (777912408, "d902bd8cdcfc739af06809ac557b6bef25102c319ff7676d74f00331b81aa8be"),
    "talker220/model.safetensors": (1414679492, "2c852d43e7fdf216b8328ab1f62906941d5fbc97f803cdcfa4da2ee8361ce8c2"),
    "talker220/tokenizer.json": (11422836, "d67088bc18cf6eb2220bc2f163ef76b9f4fecd6076069719cf01b6b854392901"),
    "talker220/tokenizer_config.json": (498, "2091fcab26e2f0e214ffcbd3cd2dc83ac4c4dd9b27dd75a8ce974b8f03843dee"),
    "thinker/added_tokens.json": (730, "35257708ad734fa9b228a081a95dce5234479a1872a058513d5e1218880993c2"),
    "thinker/config.json": (1858, "b18b42e4dbc24ac574bcc81762b2c2f42eefeb0de6acebdb03dbeff4fe4c1685"),
    "thinker/merges.txt": (1671853, "8831e4f1a044471340f7c0a83d7bd71306a5b867e95fd870f74d0c5308a904d5"),
    "thinker/special_tokens_map.json": (355, "74c36a1934a13409214cb57d63c8ad26d155966a44b78271ffe7bd97268f47eb"),
    "thinker/tokenizer.json": (11422836, "d67088bc18cf6eb2220bc2f163ef76b9f4fecd6076069719cf01b6b854392901"),
    "thinker/tokenizer_config.json": (546, "cc3e18a47290fb826d3913cf5b8af2ddfbd42055ccdc1336a6e75a9670d9d068"),
    "thinker/vocab.json": (2776833, "ca10d7e9fb3ed18575dd1e277a2579c16d108e32f27439684afa0e10b1440910"),
    "voices/chelsie.safetensors": (2199736, "eab092b6fdcbd991340919ac6ccb0f1396f7d850ab4d48312f954a851cfbb072"),
}


DEFAULT_VOICE_FILE = "voices/chelsie.safetensors"
CLONED_DEFAULT_VOICE = (2199736, "dca0af81d8862fe22b42f110341666bd029079446cbf3a1b76e0bdc9b3d40de1")


def preview_descriptor(*, cloned_default: bool = False) -> bytes:
    files = SPEECH_FILES if not cloned_default else {**SPEECH_FILES, DEFAULT_VOICE_FILE: CLONED_DEFAULT_VOICE}
    return (json.dumps({
        "schema": PHOSPHOR_LAYER_TYPE,
        "backplane_sha256": WEIGHT_SHA256,
        "projector_sha256": PROJECTOR_SHA256,
        "speech_source": SOPHON_SOURCE,
        "speech_code_archive_sha256": ARCHIVE_SHA256,
        "speech_code_revision": UPSTREAM_COMMIT,
        "speech_files": {k: {"bytes": v[0], "sha256": v[1]} for k, v in files.items()},
    }, sort_keys=True, separators=(",", ":")) + "\n").encode()


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(8 * 1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _speech_member(name: str) -> str:
    return "speech/" + (name.replace("thinker/", "base/", 1) if name.startswith("thinker/") else name)


def pack_phosphor_layer(destination: Path, speech: Path, source_archive: Path, *, cloned_default: bool = False) -> None:
    """Reproducibly package the pinned speech assets as a single Ollama layer."""
    from io import BytesIO

    pins = json.loads(preview_descriptor(cloned_default=cloned_default))["speech_files"]
    files = {_speech_member(name): (metadata["bytes"], metadata["sha256"]) for name, metadata in pins.items()}
    files["source.tar.gz"] = (source_archive.stat().st_size, ARCHIVE_SHA256)

    def add_bytes(archive: tarfile.TarFile, name: str, data: bytes) -> None:
        info = tarfile.TarInfo(name)
        info.size = len(data)
        archive.addfile(info, BytesIO(data))

    with tarfile.open(destination, mode="x") as archive:
        add_bytes(archive, "manifest.json", preview_descriptor(cloned_default=cloned_default))
        for name, (size, digest) in files.items():
            path = source_archive if name == "source.tar.gz" else speech / name.removeprefix("speech/")
            if path.stat().st_size != size or file_sha256(path) != digest:
                raise RuntimeError(f"unexpected Sophon release source: {name}")
            info = tarfile.TarInfo(name)
            info.size = size
            with path.open("rb") as handle:
                archive.addfile(info, handle)


def verify_phosphor_layer(blob: Path) -> dict:
    with tarfile.open(blob, mode="r:") as archive:
        members = archive.getmembers()
        if (len(members) != len(SPEECH_FILES) + 2
                or {member.name for member in members} != {
                    *map(_speech_member, SPEECH_FILES), "manifest.json", "source.tar.gz",
                }):
            raise RuntimeError("unexpected file inventory in the Sophon layer")
        if any(not member.isfile() for member in members):
            raise RuntimeError("unexpected non-file member in the Sophon layer")
        legacy = preview_descriptor()
        cloned = preview_descriptor(cloned_default=True)
        with archive.extractfile("manifest.json") as manifest:
            descriptor = manifest.read(max(len(legacy), len(cloned)) + 1)
        if descriptor not in (legacy, cloned):
            raise RuntimeError("Sophon layer manifest differs from the preview pins")
        pins = json.loads(descriptor)
        for name, metadata in pins["speech_files"].items():
            if archive.getmember(_speech_member(name)).size != metadata["bytes"]:
                raise RuntimeError(f"unexpected Sophon layer member: {name}")
        return pins


def prepare_phosphor(blob: Path, root: Path) -> tuple[Path, Path]:
    """Materialize speech and worker code exclusively from the installed Ollama layer."""
    pins = verify_phosphor_layer(blob)["speech_files"]
    root.mkdir(parents=True, exist_ok=True)
    destination = root / blob.name
    entry = destination / "upstream" / "sophon_expressive" / "talker220_server.py"
    if entry.is_file():
        return destination / "speech", entry
    with TemporaryDirectory(prefix=".sophon-unpack-", dir=root) as staging:
        stage = Path(staging) / "payload"
        stage.mkdir()
        with tarfile.open(blob, mode="r:") as archive:
            files = {_speech_member(name): metadata["sha256"] for name, metadata in pins.items()}
            files["source.tar.gz"] = ARCHIVE_SHA256
            for name, digest in files.items():
                target = stage / name
                target.parent.mkdir(parents=True, exist_ok=True)
                with archive.extractfile(name) as incoming, target.open("wb") as outgoing:
                    shutil.copyfileobj(incoming, outgoing, 8 * 1024 * 1024)
                if file_sha256(target) != digest:
                    raise RuntimeError(f"Sophon asset failed SHA-256 verification: {name}")
        with tarfile.open(stage / "source.tar.gz") as archive:
            for member in archive:
                parts = PurePosixPath(member.name).parts
                if len(parts) < 3 or parts[1] != "sophon_expressive" or not member.isfile():
                    continue
                if ".." in parts or parts[0] != f"sophon-realtime-{UPSTREAM_COMMIT}":
                    raise RuntimeError("unexpected path in pinned Sophon source archive")
                target = stage.joinpath("upstream", *parts[1:])
                target.parent.mkdir(parents=True, exist_ok=True)
                with archive.extractfile(member) as incoming, target.open("wb") as outgoing:
                    shutil.copyfileobj(incoming, outgoing)
        (stage / "source.tar.gz").unlink()
        if not (stage / entry.relative_to(destination)).is_file():
            raise RuntimeError("pinned Sophon worker source is missing")
        try:
            stage.rename(destination)
        except OSError:
            if not entry.is_file():
                raise
    return destination / "speech", entry


def phosphor_cache(runtime_root: Path) -> Path:
    configured = os.environ.get("OMNI_PHOSPHOR_CACHE", "").strip()
    return Path(configured).expanduser().resolve() if configured else runtime_root / "phosphor-preview"


def phosphor_voice_layout(speech: Path) -> Path:
    """Resolve an optional private enrollment against the installed speech package."""
    configured = os.environ.get("OMNI_PHOSPHOR_VOICE_DIR", "").strip()
    if not configured:
        return speech

    layout = Path(configured).expanduser().resolve(strict=True)
    for name in ("base", "e2", "talker220"):
        if (layout / name).resolve(strict=True) != (speech / name).resolve(strict=True):
            raise RuntimeError(f"Phosphor voice profile points to different {name} assets")
    report = json.loads((layout / "voice-profile.json").read_text(encoding="utf-8"))
    voice = layout / "voices" / "chelsie.safetensors"
    if (
        not isinstance(report, dict)
        or report.get("schema") != "robit.sophon-e2e-baked-voice-profile.v1"
        or report.get("original_voice_sha256") != SPEECH_FILES["voices/chelsie.safetensors"][1]
        or report.get("original_decoder_sha256") != SPEECH_FILES["e2/model.safetensors"][1]
        or report.get("baked_voice_sha256") != file_sha256(voice)
    ):
        raise RuntimeError("Phosphor voice profile failed verification")
    return layout
