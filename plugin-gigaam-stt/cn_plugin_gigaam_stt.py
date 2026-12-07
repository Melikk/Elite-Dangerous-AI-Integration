from functools import cached_property
from pathlib import Path
from typing import Any, override

import numpy as np
import speech_recognition as sr

from lib.Config import get_cn_appdata_path
from lib import Models
from lib.Models import STTModel
from lib.PluginBase import PluginBase, PluginManifest
from .model_files import download_model_files



MODEL_PREFIX = "v4_rnnt_640ms"
MODEL_NAME = "gigaam-v4"
MODEL_URL = (
    "https://huggingface.co/csukuangfj/sherpa-onnx-nemo-transducer-punct-giga-am-v4-ru-en-2026-11-28/"
    "resolve/963201ca6ea635f0c37efa8b1d1ab62f9b47cdb1/"
)
MODEL_FILES = ("LICENSE", "encoder.int8.onnx", "decoder.onnx", "joiner.onnx", "tokens.txt")
SAMPLE_RATE = 16_000
STREAMING_MODEL_NAME = "gigaam-v4-streaming"
STREAMING_MODEL_DIR = "rnnt-streaming-640ms"
STREAMING_MODEL_URL = (
    "https://huggingface.co/ai-babai/gigaam-v4-onnx/"
    "resolve/b383b237364db47ff2e0682cde51be5396c97b7b/"
)
STREAMING_MODEL_FILES = (
    "LICENSE",
    *(f"{STREAMING_MODEL_DIR}/{name}" for name in (
        "streaming.json", "tokens.e2e.txt",
        f"{MODEL_PREFIX}_stream_frontend.onnx", f"{MODEL_PREFIX}_stream_step.int8.onnx",
        f"{MODEL_PREFIX}_e2e_decoder.onnx", f"{MODEL_PREFIX}_e2e_joint.onnx",
    )),
)


class GigaAMSTTModel(STTModel):
    def __init__(self, model_dir: Path) -> None:
        super().__init__(MODEL_NAME, provider_name="gigaam")
        self.model_dir = model_dir

    @cached_property
    def recognizer(self) -> Any:
        import sherpa_onnx

        download_model_files(
            self.model_dir, MODEL_URL, MODEL_FILES,
            "Downloading GigaAM v4 speech recognition model (about 247 MB).",
        )
        return sherpa_onnx.OfflineRecognizer.from_transducer(
            encoder=str(self.model_dir / "encoder.int8.onnx"),
            decoder=str(self.model_dir / "decoder.onnx"),
            joiner=str(self.model_dir / "joiner.onnx"),
            tokens=str(self.model_dir / "tokens.txt"),
            sample_rate=SAMPLE_RATE,
            feature_dim=64,
            provider="cpu",
            num_threads=3,
            model_type="nemo_transducer",
        )

    @override
    def transcribe(self, audio: sr.AudioData) -> str:
        pcm = audio.get_raw_data(convert_rate=SAMPLE_RATE, convert_width=2)
        if not pcm:
            return ""

        samples = np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768.0
        recognizer = self.recognizer
        stream = recognizer.create_stream()
        stream.accept_waveform(SAMPLE_RATE, samples)
        recognizer.decode_stream(stream)
        return stream.result.text.strip()


# Released COVAS builds do not expose the streaming interface yet.
# Advertise it only in builds that implement the final audio-stream contract.
StreamingSTTModel = getattr(Models, "StreamingSTTModel", None)
STREAMING_AVAILABLE = (
    isinstance(StreamingSTTModel, type)
    and issubclass(StreamingSTTModel, STTModel)
    and callable(getattr(StreamingSTTModel, "create_stream", None))
    and callable(getattr(getattr(Models, "STTAudioStream", None), "accept_audio", None))
    and callable(getattr(getattr(Models, "STTAudioStream", None), "finish", None))
)


def paragraph(content: str) -> dict[str, Any]:
    return {
        "key": "info",
        "label": None,
        "type": "paragraph",
        "readonly": True,
        "placeholder": None,
        "content": content,
    }


if STREAMING_AVAILABLE:
    class GigaAMStreamingSTTModel(StreamingSTTModel):
        def __init__(self, model_dir: Path) -> None:
            super().__init__(STREAMING_MODEL_NAME, provider_name="gigaam")
            self.model_dir = model_dir

        @cached_property
        def recognizer(self) -> Any:
            from .gigaam_streaming import GigaAMStreamingRecognizer

            download_model_files(
                self.model_dir, STREAMING_MODEL_URL, STREAMING_MODEL_FILES,
                "Downloading GigaAM v4 streaming speech model (about 252 MB).",
            )
            return GigaAMStreamingRecognizer(self.model_dir / STREAMING_MODEL_DIR)

        @override
        def create_stream(self) -> Any:
            return self.recognizer.create_stream()


class GigaAMPlugin(PluginBase):
    @override
    def __init__(self, plugin_manifest: PluginManifest):
        super().__init__(plugin_manifest)
        self.model_providers = [{
            "kind": "stt",
            "id": "stt",
            "label": "GigaAM v4",
            "slots": ["stt"],
            "settings_config": [{
                "key": "model",
                "label": "GigaAM v4",
                "fields": [paragraph(
                    "Transcribes Russian and English locally on the CPU. "
                    "The first transcription downloads about 247 MB of model files."
                )],
            }],
        }]  # type: ignore[assignment]
        if STREAMING_AVAILABLE:
            self.model_providers.append({
                "kind": "stt",
                "id": "stt-streaming",
                "label": "GigaAM v4 Streaming (Experimental)",
                "slots": ["stt"],
                "settings_config": [{
                    "key": "streaming-model",
                    "label": "GigaAM v4 Streaming",
                    "fields": [paragraph(
                        "Starts CPU transcription while you speak in Voice Detection mode. "
                        "The first transcription downloads about 252 MB of streaming model files."
                    )],
                }],
            })

    @override
    def create_model(self, provider_id: str, settings: dict[str, Any]) -> STTModel:
        assets_dir = Path(get_cn_appdata_path()) / "plugin_data"
        if provider_id == "stt":
            return GigaAMSTTModel(assets_dir / MODEL_NAME)
        if provider_id == "stt-streaming" and STREAMING_AVAILABLE:
            return GigaAMStreamingSTTModel(assets_dir / STREAMING_MODEL_NAME)
        if provider_id == "stt-streaming":
            raise ValueError("Streaming GigaAM requires a COVAS build with streaming STT support.")
        raise ValueError(f"Unknown GigaAM model provider: {provider_id}")
