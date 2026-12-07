# NudiNova AI (KannadaAI)

NudiNova AI converts supported source-language videos into Kannada translations, subtitles, and (optionally) dubbed audio. It provides a local Flask web interface for uploading a video or submitting a YouTube URL.

**VTU Mini-Project (Academic Year 2026–27)**  
**Department of Computer Science & Engineering, Government Engineering College, Hassan-573201**

- **Submitted by**: Gouramma Mantur (`4GH24CS054`), Hemalatha (`4GH24CS055`), Kavitha (`4GH24CS057`), Laxman N G (`4GH24CS063`)
- **Under the guidance of**: Ms. Rakshith Kumari G S, Department of CSE

## Architecture

The application has six processing modules, orchestrated by `app.py`:

1. **Video input and audio extraction** — `module1_video/video_processing.py` validates local video files and extracts 16 kHz mono audio with FFmpeg. The application also accepts YouTube URLs through `yt-dlp`; the optional bgutil helper can assist with YouTube token generation.
2. **Speech recognition** — `module2_speech/speech_to_text.py` uses Faster-Whisper for English and automatic language detection. Its IndicConformer ONNX mapping currently supports Hindi (`hi`), Telugu (`te`), Tamil (`ta`), Malayalam (`ml`), Marathi (`mr`), and Bengali (`bn`). Indic speech recognition also loads Silero VAD through `onnx-asr`.
3. **Translation** — `module3_translation/translate.py` uses a local CTranslate2 INT8 NLLB model to translate into Kannada. `module3_translation/terms.json` contains terminology rules.
4. **Dubbing and audio synchronization** — `module4_dubbing/dubbing.py` optionally synthesizes Kannada speech with Microsoft Edge TTS and synchronizes the audio segments.
5. **Subtitle generation** — `module5_subtitles/subtitle_generator.py` generates Kannada SRT and WebVTT subtitles.
6. **Video rendering** — `module6_video_output/video_generator.py` combines the video, audio, and subtitles, then validates the rendered file.

`templates/index.html` provides the web interface. The app supports dubbed audio with subtitles and a subtitles-only mode.

## Installation (Windows)

### 1. Install Python dependencies

Python 3.14 is the version used by the project launch configuration. From PowerShell, in the project directory:

```powershell
py -3.14 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

If Python 3.14 is not installed, use an installed Python version supported by all packages in `requirements.txt` and substitute its launcher version when creating the virtual environment.

### 2. Install FFmpeg and FFprobe

Install an FFmpeg distribution that includes both `ffmpeg` and `ffprobe`, then add its `bin` directory to the Windows `PATH`. Open a new terminal and verify both commands are available:

```powershell
ffmpeg -version
ffprobe -version
```

### 3. Start the application

From the activated virtual environment and project directory:

```powershell
python app.py
```

Open <http://127.0.0.1:5000> in a browser. The app creates its runtime folders as needed. Uploaded media and generated outputs are local runtime data and are not part of the source checkout.

## Models and network access

Model weights are not included in this repository. The application downloads and caches models on first use, so allow network access and enough disk space before processing:

- **Faster-Whisper:** defaults to the `small` model and tries the `base` model as a fallback. The model is downloaded automatically if it is not already cached.
- **IndicConformer:** automatically downloads the relevant INT8 ONNX model and configuration for the selected supported Indic language (Hindi, Telugu, Tamil, Malayalam, Marathi, or Bengali).
- **Silero VAD:** loaded through `onnx-asr` when Indic recognition is used; the dependency obtains/manages the model as needed. It is not stored in this repository.
- **NLLB translation:** automatically downloads `JustFrederik/nllb-200-distilled-600M-ct2-int8` the first time translation is needed. This model is licensed **CC-BY-NC-4.0** and is restricted to non-commercial use; review the model license before any commercial use or distribution.

No model files need to be manually copied into the project. Downloads are cached by the model libraries in the local user environment. Initial downloads can be large and require internet access.

**Edge TTS** requires an internet connection while generating dubbed audio. The subtitles-only mode does not synthesize speech. FFmpeg and FFprobe are separate system programs and are not installed by `requirements.txt`.

## Optional YouTube helper (bgutil)

YouTube URL processing uses `yt-dlp` from `requirements.txt`. The bgutil proof-of-origin-token helper is optional; the application activates its integration only when `bgutil-ytdlp-pot-provider/server/build/main.js` exists. Without the helper, YouTube downloads still use the regular `yt-dlp` path, which may not work for videos that require a proof-of-origin token.

The helper is not vendored in this project because it is a separate Git repository. To install it locally at the path expected by the application, from the project root:

```powershell
git clone --single-branch --branch 2.0.2 https://github.com/Brainicism/bgutil-ytdlp-pot-provider.git bgutil-ytdlp-pot-provider
Set-Location .\bgutil-ytdlp-pot-provider\server
npm ci
npx tsc
python -m pip install -e ..\plugin
Set-Location ..\..
```

This requires Git, Node.js 22 or later, npm, and the project's Python virtual environment to be active. `npm ci` installs the helper's dependencies; `npx tsc` creates the `server/build/main.js` file checked by the app; the final command installs the helper plugin into the active Python environment that contains `yt-dlp`. Keep the helper plugin and server checkout on compatible versions. The helper's `node_modules/` and `.git/` metadata are local installation data and should not be committed to this project.

## Dependencies

Python packages are listed in `requirements.txt`, including Flask, Faster-Whisper, CTranslate2, `onnx-asr`, ONNX Runtime, Hugging Face Hub, Tokenizers, NumPy, Edge TTS, `yt-dlp`, and Requests. FFmpeg/FFprobe, and the optional helper's Node.js/npm toolchain, must be installed separately as described above.
