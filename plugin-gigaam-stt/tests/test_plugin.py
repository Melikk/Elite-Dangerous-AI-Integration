import importlib
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]


def module(name, **attrs):
    obj = types.ModuleType(name)
    vars(obj).update(attrs)
    return obj


class STTModel:
    def __init__(self, model_name, provider_name=None):
        self.model_name = model_name
        self.provider_name = provider_name


class PluginBase:
    def __init__(self, manifest):
        self.plugin_manifest = manifest


class AudioStream:
    def accept_audio(self, data):
        raise NotImplementedError

    def finish(self):
        raise NotImplementedError


class StreamingModel(STTModel):
    def create_stream(self):
        raise NotImplementedError


class PluginTests(unittest.TestCase):
    def load(self, supports_streaming):
        pkg = module("mock_plugin", __path__=[str(ROOT)])
        models = module("lib.Models", STTModel=STTModel)
        if supports_streaming:
            models.StreamingSTTModel = StreamingModel
            models.STTAudioStream = AudioStream
        appdata = tempfile.TemporaryDirectory()
        self.addCleanup(appdata.cleanup)
        with patch.dict(sys.modules, {
            "mock_plugin": pkg,
            "lib": module("lib", __path__=[], Models=models),
            "lib.Config": module("lib.Config", get_cn_appdata_path=lambda: appdata.name),
            "lib.Models": models,
            "lib.PluginBase": module("lib.PluginBase", PluginBase=PluginBase, PluginManifest=dict),
            "lib.Logger": module("lib.Logger", show_chat_message=lambda *_: None),
            "numpy": module("numpy"),
            "speech_recognition": module("speech_recognition", AudioData=object),
        }):
            return importlib.import_module("mock_plugin.cn_plugin_gigaam_stt")

    def test_release_host_advertises_only_whole_utterance(self):
        entry = self.load(False)
        plugin = entry.GigaAMPlugin({})
        self.assertEqual([p["id"] for p in plugin.model_providers], ["stt"])
        model = plugin.create_model("stt", {})
        self.assertEqual(model.model_name, "gigaam-v4")
        self.assertFalse(model.model_dir.exists())
        with self.assertRaisesRegex(ValueError, "requires a COVAS"):
            plugin.create_model("stt-streaming", {})

    def test_streaming_capable_host_registers_both(self):
        entry = self.load(True)
        plugin = entry.GigaAMPlugin({})
        self.assertEqual([p["id"] for p in plugin.model_providers], ["stt", "stt-streaming"])
        model = plugin.create_model("stt-streaming", {})
        self.assertIsInstance(model, StreamingModel)
        self.assertFalse(model.model_dir.exists())
        self.assertNotIn("recognizer", model.__dict__)

    def test_empty_audio_does_not_start_download(self):
        entry = self.load(False)
        model = entry.GigaAMPlugin({}).create_model("stt", {})
        empty = types.SimpleNamespace(get_raw_data=lambda **kwargs: b"")
        with patch.object(entry, "download_model_files", side_effect=AssertionError):
            self.assertEqual(model.transcribe(empty), "")
