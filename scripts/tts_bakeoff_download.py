"""Downloads the model files for the TTS bake-off into data/tts-bakeoff/models (run with the scratch venv). No login is used."""
import os, sys
os.environ["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"
from huggingface_hub import hf_hub_download
root = sys.argv[1]
K = "onnx-community/Kokoro-82M-v1.0-ONNX"
for f in ["config.json", "tokenizer.json", "tokenizer_config.json", "onnx/model_quantized.onnx", "onnx/model_fp16.onnx", "onnx/model.onnx"]:
    hf_hub_download(K, f, local_dir=f"{root}/kokoro"); print("ok", K, f, flush=True)
C = "ResembleAI/chatterbox-turbo-ONNX"
for f in ["config.json", "generation_config.json", "tokenizer.json", "tokenizer_config.json"] + [
        f"onnx/{n}_quantized.onnx{s}" for n in ["conditional_decoder", "embed_tokens", "language_model", "speech_encoder"] for s in ["", "_data"]]:
    hf_hub_download(C, f, local_dir=f"{root}/chatterbox"); print("ok", C, f, flush=True)
