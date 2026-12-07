# GigaAM v4 STT for COVAS:NEXT

A community plugin for Russian and English on-device speech recognition on the CPU.
Derived from [Melikk's COVAS:NEXT PR #357](https://github.com/RatherRude/Elite-Dangerous-AI-Integration/pull/357).

- **GigaAM v4** supports current COVAS:NEXT plugin hosts. It transcribes whole phrases.
- **GigaAM v4 Streaming (Experimental)** is available only on a COVAS build implementing the streaming STT interface from #357. In Voice Detection mode it can start inference while you speak and delivers final text after the usual silence threshold. Push-to-talk still submits a whole phrase.

## Windows installation from source

1. Install 64-bit Python 3.12. Open PowerShell in this directory and run `py -3.12 pack.py`.
2. Close COVAS:NEXT. Extract the ZIP from `dist` into a new directory, for example
   `%APPDATA%\com.covas-next.ui\plugins\gigaam-stt`. The directory should contain
   `manifest.json` and `cn_plugin_gigaam_stt.py` directly, not another ZIP or subfolder.
3. Restart COVAS:NEXT and select **GigaAM v4** as the STT provider. Don't install this
   side-by-side with the original #357 build unless you want duplicate choices.
4. Allow the first transcription to finish downloading the selected model. Later transcription
   runs locally. To uninstall, select another provider, close COVAS and remove the plugin folder.

Build on the same OS and architecture as your COVAS installation. On Linux, run
`python3.12 pack.py` and use the [COVAS plugin installation guide](https://ratherrude.github.io/Elite-Dangerous-AI-Integration/plugins/).
If the host already includes all four pinned dependencies, you may use `pack.py --no-deps`.

## Model files and licensing

Model weights are not bundled. The download uses pinned public repositories, and microphone
audio is not included in those downloads. The model files and their licenses are saved under
`plugin_data/gigaam-v4` (~247 MB) or `plugin_data/gigaam-v4-streaming` (~252 MB) in COVAS application data.
The code is MIT-licensed; [GigaAM v4](https://huggingface.co/ai-sage/GigaAM-v4) and each pinned ONNX export
provide their own MIT license: [whole-utterance export](https://huggingface.co/csukuangfj/sherpa-onnx-nemo-transducer-punct-giga-am-v4-ru-en-2026-11-28/tree/963201ca6ea635f0c37efa8b1d1ab62f9b47cdb1) and
[streaming export](https://huggingface.co/ai-babai/gigaam-v4-onnx/tree/b383b237364db47ff2e0682cde51be5396c97b7b).

## Checks for a test build

Run `python -m unittest discover -s tests`. Then confirm the provider appears on an
unmodified COVAS install, transcribe a short Russian phrase and an English command,
and repeat without network after model download. With a streaming-capable core,
repeat in Voice Detection and push-to-talk. Check that there is exactly one final
transcript per phrase and that switching back to the ordinary provider still works.
