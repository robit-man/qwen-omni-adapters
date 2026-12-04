"""Run the existing Omni speech endpoints against Sophon's loopback worker."""

import argparse

from waitress import serve

from qwen_omni_adapters.sophon_speech import SophonSpeech, create_app

parser = argparse.ArgumentParser()
parser.add_argument("--worker-port", type=int, required=True)
parser.add_argument("--port", type=int, required=True)
options = parser.parse_args()
worker = SophonSpeech(f"ws://127.0.0.1:{options.worker_port}/tts")
serve(create_app(worker), host="127.0.0.1", port=options.port, threads=4)
