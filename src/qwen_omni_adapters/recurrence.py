"""Build a fixed-depth native Inkling launch from the installed GGUF header."""

from __future__ import annotations

import os
import re
import sys
from pathlib import Path
from typing import Any

INKLING_LOOP_KEY = "inkling2_loop.loop.count"
# The separate Omni media worker is pinned to llama.cpp b12651.
OMNI_LAYER_SLOTS = 512


def command_loop_override(command: list[str]) -> int | None:
    prefix = INKLING_LOOP_KEY + "=int:"
    for i, flag in enumerate(command[:-1]):
        if flag == "--override-kv" and command[i + 1].startswith(prefix):
            return int(command[i + 1][len(prefix):])
    return None


def _scalar(reader: Any, name: str) -> int:
    field = reader.fields[name]
    return int(field.parts[field.data[-1]].reshape(-1)[0])


def configured_loop_args(model: Path) -> list[str]:
    """Opt-in service parameter. A new server owns a fresh cache for this depth."""

    raw = os.environ.get("OMNI_INKLING_NUM_LOOPS", "").strip()
    if not raw:
        return []
    if not re.fullmatch(r"[1-9][0-9]{0,2}", raw):
        raise ValueError("OMNI_INKLING_NUM_LOOPS must be a positive integer")
    from gguf import GGUFReader

    reader = GGUFReader(model, mode="r")
    field = reader.fields["general.architecture"]
    architecture = bytes(field.parts[field.data[-1]]).decode("utf-8")
    if architecture != "inkling2_loop":
        raise ValueError("OMNI_INKLING_NUM_LOOPS requires an Inkling loop GGUF")
    physical = _scalar(reader, "inkling2_loop.block_count")
    start = _scalar(reader, "inkling2_loop.loop.start")
    end = _scalar(reader, "inkling2_loop.loop.end")
    if not 1 <= start < end <= physical <= OMNI_LAYER_SLOTS:
        raise ValueError("invalid Inkling loop layer metadata")
    varying = "inkling2_loop.loop.varying"
    minimum = 1 if varying in reader.fields and _scalar(reader, varying) else 2
    maximum = 1 + (OMNI_LAYER_SLOTS - physical) // (end - start)
    loops = int(raw)
    if not minimum <= loops <= maximum:
        raise ValueError(f"OMNI_INKLING_NUM_LOOPS must be in [{minimum}, {maximum}] for this GGUF")
    return ["--override-kv", f"{INKLING_LOOP_KEY}=int:{loops}"]


if __name__ == "__main__":
    try:
        print(*configured_loop_args(Path(sys.argv[1])))
    except (KeyError, OSError, ValueError) as error:
        sys.exit(str(error))
