# Phosphor IQ3_XXS

Phosphor is an experimental voice-enabled Inkling Omni package for Qwen Omni Adapters on Jetson AGX Orin. One Ollama tag contains the language weights, trained audio and vision projector, and streaming speech weights.

## Quickstart

```sh
ollama pull robit/phosphor:iq3-xxs-preview
```

In Qwen Omni Adapters, open the tray model list and select **Phosphor IQ3_XXS (Orin preview)**. Use the tray to download and activate the package. The standard Ollama pull installs the package, and Qwen Omni Adapters runs the speech path.

For a fresh Orin deployment, set `OMNI_PHOSPHOR_PYTHON` in the checkout’s `.env` to the Python executable with the JetPack CUDA build of PyTorch and the speech runtime dependencies. `OMNI_PHOSPHOR_PYTHONPATH` can point to separately installed speech dependencies. Then run `./deploy.sh phosphor` from the Qwen Omni Adapters checkout.

The preview uses a 4,096-token context. Its speech layer includes the default voice profile enrolled from three recordings. Pull the current tag with an updated Qwen Omni Adapters checkout to use the bundled profile automatically. You can select a private enrollment with `OMNI_PHOSPHOR_VOICE_DIR` on the appliance.

## Upstream credits

- Thinking Machines Lab released the [Inkling 2 Mini model](https://huggingface.co/thinkingmachines/Inkling-2-Mini).
- The language layer uses the [Xylolabs IQ3_XXS quantization](https://huggingface.co/Xylolabs/Inkling-2-Mini-GGUF/tree/7d027f2ab6a4daf6f009e31fd7cf3dfd322bb1d6).
- Adventists.ai released the [Sophon Realtime E2E speech engine](https://github.com/adventists-ai/sophon-realtime) and its [speech weights](https://huggingface.co/adventists-ai/Sophon-Realtime-4B-E2E). The package retains the upstream license and notice files.
