"""Launch the pinned standalone worker with its tested Orin memory profile."""

import argparse
import gc
import os
import runpy
import sys

import torch
from aiohttp import web

parser = argparse.ArgumentParser()
parser.add_argument("--entry", required=True)
parser.add_argument("--model-dir", required=True)
parser.add_argument("--port", type=int, required=True)
args = parser.parse_args()
if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (8, 7):
    raise RuntimeError("this preview requires CUDA on an Orin SM87 device")
total = torch.cuda.get_device_properties(0).total_memory
torch.cuda.set_per_process_memory_fraction(min(1.0, 9 * 2**30 / total))
os.environ.update(
    SOPHON_MODEL_DIR=args.model_dir,
    HF_HUB_OFFLINE="1",
    TRANSFORMERS_OFFLINE="1",
    S220_SLOTS="1",
    S220_PREP_WARM="0",
    S220_KVC_WARM="0",
    S220_AD_GRAPH="0",
    S220_HIFT_GRAPH="0",
    S220_E2B_ALL="0",
    E2V2_KVCG="0",
)
run_app = web.run_app


def release_warmup_cache(*app_args, **kwargs):
    gc.collect()
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    return run_app(*app_args, **kwargs)


web.run_app = release_warmup_cache
sys.argv = [args.entry, "--port", str(args.port)]
runpy.run_path(args.entry, run_name="__main__")
