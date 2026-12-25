<div align="center">

<img src="docs/logo-banner.svg" alt="kokorodoki" width="420">

**Offline text-to-speech for your desktop, powered by Kokoro-82M.**
Read text aloud in real time, follow along in a read-along window, or send any selection to a background daemon with a hotkey.

[![CI](https://github.com/qorvyx/kokorodoki/actions/workflows/ci.yml/badge.svg?branch=master)](https://github.com/qorvyx/kokorodoki/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/qorvyx/kokorodoki)](https://github.com/qorvyx/kokorodoki/releases/latest)
[![License: GPL-3.0-or-later](https://img.shields.io/badge/license-GPL--3.0--or--later-blue)](LICENSE)
[![Python 3.12](https://img.shields.io/badge/python-3.12-3776AB?logo=python&logoColor=white)](https://www.python.org/downloads/)
[![Platforms](https://img.shields.io/badge/platform-Linux%20%7C%20Windows-lightgrey)](#install)

[Install](#install) · [Usage](#usage) · [GUI](#gui) · [Daemon](#daemon-and-hotkeys) · [Docker](#docker) · [Docs](#documentation)

</div>

---

kokorodoki runs the [Kokoro-82M](https://huggingface.co/hexgrad/Kokoro-82M) open-weight
TTS model on your own machine, on an NVIDIA GPU (CUDA) or the CPU. Nothing is sent to a
server. Use it from an interactive console, a one-shot CLI, a Qt read-along window, or a
daemon that reads whatever you select.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/gui-evening.png">
  <source media="(prefers-color-scheme: light)" srcset="docs/images/gui-morning.png">
  <img src="docs/images/gui-evening.png" alt="The kokorodoki window reading a text: the current sentence is highlighted, text already read is faded, and a time bar sits above the playback controls" width="720">
</picture>

🎧 [Listen to a sample (voice `af_heart`)](examples/welcome.wav)

https://github.com/user-attachments/assets/103b6bd0-0010-4c3d-a373-cf4b218a05a0

## Features

- **Runs offline** with Kokoro-82M, on CUDA or CPU.
- **9 languages, 54 voices**: English (US and UK), Spanish, French, Hindi, Italian,
  Brazilian Portuguese, Japanese and Mandarin Chinese.
- **Read-along GUI** (Qt): highlights the sentence and the word being spoken, follows the
  voice, fades text already read; click any word or point of the time bar to read from
  there. Evening (dark) and Morning (light) themes.
- **Daemon and `doki` client**: bind a hotkey to read the selected text, or the clipboard,
  including images, which are read with OCR (easyocr).
- **Playback control** everywhere: pause, resume, skip, go back, change voice, language
  and speed while reading.
- **Subtitles to timed audio**: an `.srt` file becomes a WAV that follows its timestamps.
- **Export to WAV** from the CLI or the GUI.
- **Docker image** with GPU support: `ghcr.io/qorvyx/kokorodoki`.
- **Linux and Windows.** macOS is not supported.

> [!NOTE]
> The CPU works, but a CUDA GPU is much faster. On the CPU, expect a short wait before
> each passage starts.

## Install

### Requirements

- Python 3.12 (uv can download it for you)
- [uv](https://docs.astral.sh/uv/#installation)
- `portaudio` and `espeak`
- For the daemon on Linux: `wl-clipboard` (Wayland) or `xclip` (X11)
- Optional, for GPU: an NVIDIA driver and the [CUDA Toolkit](https://developer.nvidia.com/cuda-toolkit)

### Linux system packages

<details open>
<summary>Debian / Ubuntu</summary>

```bash
sudo apt update && sudo apt install -y python3.12 python3.12-dev portaudio19-dev espeak wl-clipboard
```

Debian 13 has no `python3.12` packages: install only `portaudio19-dev espeak wl-clipboard`
and let uv download Python 3.12.
</details>

<details open>
<summary>Fedora / RHEL</summary>

```bash
sudo dnf install -y python3.12 python3.12-devel portaudio espeak wl-clipboard
```
</details>

Use `xclip` instead of `wl-clipboard` on X11. The GUI's Qt libraries come with the Python
packages; a minimal system without a desktop may also need
`libegl1 libxkbcommon0 libfontconfig1` (and `libxcb-cursor0` on X11).

### Windows

Follow [docs/windows.md](docs/windows.md): it covers eSpeak NG, the C++ build tools and
the CUDA build of PyTorch.

### Install kokorodoki

**As a tool** (puts `kokorodoki`, `doki` and `kokorodoki-install-service` on your `PATH`):

```bash
uv tool install -p python3.12 https://github.com/qorvyx/kokorodoki/archive/refs/heads/master.zip
```

With Japanese and Chinese support:

```bash
uv tool install -p python3.12 "https://github.com/qorvyx/kokorodoki/archive/refs/heads/master.zip[japanese,chinese]"
```

Remove it with `uv tool uninstall kokorodoki`.

**From source:**

```bash
git clone https://github.com/qorvyx/kokorodoki
cd kokorodoki
uv sync                                # add --extra japanese --extra chinese if needed
uv run kokorodoki
```

From a checkout, prefix commands with `uv run` (`uv run kokorodoki`, `uv run doki`), or use
the wrappers in [`scripts/`](scripts/). `python -m kokorodoki` also works.

The first run downloads the Kokoro model, the nltk sentence data and, on first OCR use,
the easyocr models. `kokorodoki --setup` downloads them ahead of time and exits.

## Quick start

```bash
kokorodoki                                 # interactive console
kokorodoki --gui                           # read-along window
kokorodoki -t "Hello, world!"              # speak once and exit
kokorodoki -t "Hello, world!" -o hello.wav # save to a file instead
```

## Usage

### Command line

| Task | Command |
| --- | --- |
| Speak a text | `kokorodoki -t "Hello, world!"` |
| Read a text file | `kokorodoki -f notes.txt` |
| Save to a WAV file | `kokorodoki -l b -v bf_lily -t "Generate audio" -o out.wav` |
| Subtitles to timed audio | `kokorodoki -f subtitles.srt -o timed.wav` |
| Try every voice of a language | `kokorodoki -l a -t "All voices" --all` |
| Spanish, voice `ef_dora`, 1.2× speed | `kokorodoki -l e -v ef_dora -s 1.2` |
| List languages / voices | `kokorodoki --list-languages` · `kokorodoki --list-voices b` |
| Force the CPU | `kokorodoki --device cpu` |
| Version | `kokorodoki --version` |

<details>
<summary>All options (<code>kokorodoki --help</code>)</summary>

| Option | Description |
| --- | --- |
| `--language`, `-l` | Language code (default `a`, American English) |
| `--voice`, `-v` | Voice (default `af_heart`, or the first voice of `--language`) |
| `--speed`, `-s` | Speed, 0.5 to 2.0 (default 1.2) |
| `--device` | `cuda` or `cpu` (default: CUDA when available) |
| `--text`, `-t` | Text to read, then exit |
| `--file`, `-f` | Text or `.srt` file to read, then exit (`.srt` is detected by extension) |
| `--output`, `-o` | Write a WAV file instead of playing (with `--text` or `--file`) |
| `--all` | Read with every voice of the language (with `--text` or `--file`) |
| `--gui`, `-g` | Open the GUI |
| `--theme` | GUI theme: `evening`, `morning` or `system` (old numbers 1-4 and 5-7 still work) |
| `--themes` | List the GUI themes |
| `--daemon` | Run the background daemon |
| `--port` | Daemon port (default `5600`) |
| `--max-memory` | Daemon, Linux only: restart when idle and above this many MB, `0` disables (default 3000 on CPU, 0 on GPU) |
| `--setup` | Download the models and exit |
| `--list-languages` | List languages |
| `--list-voices [LANG]` | List voices, optionally for one language |
| `--history-off` | Don't save console history |
| `--verbose`, `-V` | Print what is being done |
| `--ctrl_c_off`, `-c` | Ctrl+C doesn't stop playback |
| `--version` | Show the version |

</details>

### Console

`kokorodoki` with no mode opens an interactive prompt. Type text to hear it; lines
starting with `!` are commands. History is kept in `.kokorodoki_history` in the current
directory.

```text
> Hello world!
> !lang b
> !voice bf_emma
> !speed 1.5
> !quit
```

<details>
<summary>Console commands</summary>

| Command | Action |
| --- | --- |
| `!stop`, `!s` | Stop playback |
| `!pause`, `!p` / `!resume`, `!r` | Pause / resume |
| `!next`, `!n` / `!back`, `!b` | Next / previous sentence |
| `!lang <code>` | Change language, e.g. `!lang b` |
| `!voice <name>` | Change voice, e.g. `!voice af_bella` |
| `!speed <value>` | Change speed (0.5–2.0) |
| `!list_langs` | List languages |
| `!list_voices` | List voices for the current language |
| `!list_all_voices` | List voices for all languages |
| `!status` | Show current settings |
| `!clear` / `!clear_history` | Clear the screen / the history |
| `!verbose` | Toggle verbose output |
| `!ctrlc` | Toggle whether Ctrl+C stops playback |
| `!help`, `!h` | Show help |
| `!quit`, `!q` | Exit |

</details>

### GUI

```bash
kokorodoki --gui
kokorodoki --gui --theme morning
```

The window opens at once; the status line shows "Loading Kokoro…" while the model loads. Type or paste
text, open a `.txt`, `.md` or `.srt` file (subtitles are read without their timestamps),
read the text of an image with OCR, or drop a file on the window.

While reading, the current sentence and word are highlighted and kept in view. Scroll
away and **Back to sentence N** brings you back. Click a sentence, a word, or a point of
the time bar to read from there. The download button (`Ctrl+S`) saves the text as a WAV
file in the background.

Settings (`Ctrl+,`) hold the theme, text size, **Fade text already read**, **Follow the
voice** and the time bar style (continuous, or one segment per sentence). They are
remembered between sessions.

The voice chip (`V`) opens the voice sheet: pick an engine, a language and a voice.
Engines whose extra isn't installed are greyed out (the tooltip gives the install
command), and an engine not downloaded yet says how much its first use downloads.
Switching engines stops the reading and loads the new one in the background; it waits
while an audio export runs. The app remembers the engine and, per engine, the last
language and voice; `--engine` on the command line wins. The speed slider works for every
engine; Pocket TTS is time-stretched, which can sound a little less natural above 1.5x.

With Pocket TTS the sheet also lists **Your voices** (play a sample, delete) and an
**Add a voice** button: tick the consent box, choose a WAV, FLAC, OGG or MP3 file or
record 10-30 s with the microphone while reading the text shown, give it a name and a
language, then **Make voice**; a short sample plays when it's ready. Copying a voice
needs Kyutai's gated weights: if no Hugging Face token is found, the dialog shows the
steps (accept the terms, `uvx --from huggingface_hub hf auth login`, **Check again**). The app never stores the
token. The first time Pocket TTS is picked it asks whether you want to copy voices, so
its 219 MB per language is only downloaded once; if both copies end up on disk it offers
to delete the one without cloning.

| Action | Keys |
| --- | --- |
| Play / pause | `Space` |
| Previous / next sentence | `←` / `→` |
| Stop | `S` |
| Slower / faster | `[` / `]` |
| Choose a voice | `V` |
| Back to the current sentence | `F` |
| Edit the text / stop editing | `E` / `Esc` |
| Open a file | `Ctrl+O` |
| Read text from an image | `Ctrl+Shift+O` |
| Paste and replace the text | `Ctrl+Shift+V` |
| Save the audio as WAV | `Ctrl+S` |
| Settings | `Ctrl+,` |
| Switch Evening / Morning | `Ctrl+Shift+L` |
| Quit | `Ctrl+Q` |

Single-key shortcuts work when the text is not being edited. While reading or paused
the text is locked; when stopped, press `Esc` to leave the text first.

### Daemon and hotkeys

The daemon keeps the model loaded in the background. The `doki` client sends it the
selected text, or with `-c` the clipboard (text or an image, which is read with OCR).

```bash
kokorodoki --daemon     # start it (or use the systemd service below)
doki                    # read the selected text
doki -c                 # read the clipboard
doki --pause            # or --resume, --stop, --next, --back
doki -v af_sky          # change voice for the next reads
doki --exit             # stop reading and shut the daemon down
```

<details>
<summary>All <code>doki</code> options</summary>

| Option | Description |
| --- | --- |
| `--clipboard`, `-c` | Read the clipboard (text or image) instead of the selection |
| `--stop`, `--pause`, `--resume` | Playback control |
| `--next`, `--back` | Next / previous sentence |
| `--exit` | Stop reading and shut the daemon down |
| `--status` | Show the daemon's current settings |
| `--language`, `-l` / `--voice`, `-v` / `--speed`, `-s` | Change settings |
| `--list-languages` / `--list-voices [LANG]` | List languages / voices |
| `--port` | Daemon port, if not `5600` |
| `--version` | Show the version |

</details>

**Bind hotkeys.** Add custom shortcuts in your desktop's keyboard settings (for example
GNOME → Settings → Keyboard → Custom Shortcuts) for `doki`, `doki -c`, `doki --pause`,
`doki --resume`, `doki --stop`, `doki --next` and `doki --back`. If you prefer buttons,
[floatingtoolbar](https://github.com/markd89/floatingtoolbar) by markd89 is a small Qt
toolbar for the same commands.

**Run it as a systemd user service** (Linux, tool install):

```bash
kokorodoki-install-service              # writes ~/.config/systemd/user/kokorodoki.service
systemctl --user daemon-reload
systemctl --user enable --now kokorodoki.service
systemctl --user status kokorodoki.service
```

The daemon listens on `127.0.0.1:5600` and has no authentication. The default port sits
outside 5555–5585 on purpose: the Android `adb` server scans those ports and would hold
the daemon's connections open.

### Subtitles (SRT)

An `.srt` file passed to `--file` is detected by its extension and turned into audio
that follows the subtitle timestamps.

```bash
kokorodoki -f subtitles.srt -l a -v af_heart -o timed.wav
```

Try it with [examples/example_subtitles.srt](examples/example_subtitles.srt); details
are in [docs/srt.md](docs/srt.md).

## Docker

A GPU image is published for every release, so you don't need to build it (about 8 GB):

```bash
docker pull ghcr.io/qorvyx/kokorodoki:latest
```

The compose files in [`docker/`](docker/) run the console, GUI, daemon and file-export
services. They need the NVIDIA Container Toolkit and access to the host's sound; see
[docs/docker.md](docs/docker.md) for setup.

## Configuration

Settings are passed as options; the GUI also remembers its own settings. One
environment variable exists:

| Variable | Effect |
| --- | --- |
| `KOKORODOKI_HOST` | Address the daemon binds to (default `127.0.0.1`). The Docker compose daemon sets `0.0.0.0` so the published port works. Don't expose it to a network: the daemon has no authentication. |

## Languages and voices

| Code | Language | Voices |
| --- | --- | ---: |
| `a` | American English | 20 |
| `b` | British English | 8 |
| `e` | Spanish | 3 |
| `f` | French | 1 |
| `h` | Hindi | 4 |
| `i` | Italian | 2 |
| `p` | Brazilian Portuguese | 3 |
| `j` | Japanese (needs the `japanese` extra) | 5 |
| `z` | Mandarin Chinese (needs the `chinese` extra) | 8 |

Run `kokorodoki --list-voices` for the names.

## Engines

Kokoro is the default engine. Others are optional extras; `kokorodoki --list-engines`
shows which are installed. The Install column is for a source checkout; installed as a
uv tool, add the extra to the install URL instead, for example
`uv tool install -p python3.12 "kokorodoki[pocket] @ https://github.com/qorvyx/kokorodoki/archive/refs/heads/master.zip"`
(`kokorodoki[paradee,pocket]` for both).

| Engine | Install | Languages | Notes |
| --- | --- | --- | --- |
| `kokoro` | included | all above | GPU or CPU |
| `paradee` | `uv sync --inexact --extra paradee` | `a` `b` `e` `f` `h`, 8 voices | [Paradee-8M](https://huggingface.co/sahilmahendrakar/Paradee-8M-v1.3), distilled from Kokoro; CPU only, about 40x real time, 8.5 MB model |
| `pocket` | `uv sync --inexact --extra pocket` | `a` `b` `e` `f` `i` `p` `de` `nl`, 25 voices | [Pocket TTS](https://huggingface.co/kyutai/pocket-tts) (Kyutai); GPU or CPU (about 0.6 GB VRAM), copies a voice, 219 MB per language |

Pick one with `--engine paradee`, or name a voice with its engine: `--voice
paradee:ff_siwis`. In the console or daemon, `!engine paradee` switches; `!engine pocket f estelle` loads it
straight in a language and voice (`doki --engine pocket -l f` sends that, so no other
language is loaded first). Only one engine is in memory at a time. `kokorodoki --setup --engine
pocket -l f` downloads an engine's files ahead of time.

### Pocket TTS

- Every Pocket voice reads every Pocket language (German `de` and Dutch `nl` are Pocket
  only). Pocket has no speed control of its own: other speeds are time-stretched, which
  keeps the pitch but can sound a little less natural above 1.5x. Words are highlighted
  by an estimate, not exact times.
- The voices `cosette` and `jean` are left out: their recordings are licensed for
  non-commercial use only.
- **Copying a voice** (Add a voice in the GUI, `!clone <file> <name>` in the console) needs Kyutai's gated
  weights: open [huggingface.co/kyutai/pocket-tts](https://huggingface.co/kyutai/pocket-tts),
  accept the terms, then run `hf auth login` (or set `HF_TOKEN`) before Pocket loads.
  `hf` comes with huggingface_hub: run it as `uvx --from huggingface_hub hf auth login`,
  or `.venv/bin/hf auth login` in a source checkout.
  Without a token kokorodoki uses the ungated weights, which read the built-in voices only.
  Use 10-30 s of one person speaking, without music; only the first 30 s are used. The
  terms forbid copying a voice without the speaker's explicit consent and passing the
  result off as a real recording; `!clone` asks you to confirm.
- Copied voices are saved per Pocket model (one per language, e.g. `english`, which
  American and British English share) in `~/.local/share/kokorodoki/voices/pocket/<model>/`
  (`%LOCALAPPDATA%\kokorodoki\voices\pocket\<model>\` on Windows): the voice state, the
  reference clip and its details. Use one with `!voice user:<name>`.

## Troubleshooting

- **First start is slow:** the model and nltk data download once. Run
  `kokorodoki --setup` to fetch them ahead of time.
- **Slow on the CPU:** kokorodoki uses CUDA by default when PyTorch can see your GPU.
  If it can't, check the NVIDIA driver; on Windows, install the CUDA build of PyTorch as
  [docs/windows.md](docs/windows.md) explains.
- **`doki` reads nothing:** check that the daemon runs (`doki --status`), and on Linux
  that `wl-clipboard` or `xclip` is installed for your session type.
- **The GUI won't start on a minimal system:** install the Qt libraries listed under
  [Linux system packages](#linux-system-packages).

## Documentation

| Guide | |
| --- | --- |
| [docs/windows.md](docs/windows.md) | Windows setup, including GPU |
| [docs/docker.md](docs/docker.md) | Docker and compose services |
| [docs/srt.md](docs/srt.md) | Subtitles to timed audio |
| [docs/releasing.md](docs/releasing.md) | How releases are made |
| [CHANGELOG.md](CHANGELOG.md) | What changed in each version |

## Development

```bash
uv sync --extra dev
uvx ruff check src tests
uvx ruff format src tests
uv run --extra dev pytest
```

The code lives in `src/kokorodoki/`, with the Qt window in `src/kokorodoki/gui/`. Tests
need no model, audio device or network: the GUI tests run offscreen
(`QT_QPA_PLATFORM=offscreen`) with a fake player. CI runs lint and tests on every push
and pull request.

Bug reports and feature requests are welcome in
[Issues](https://github.com/qorvyx/kokorodoki/issues). For a change, fork the repository,
make a branch, and open a pull request.

## License and credits

kokorodoki is licensed under the [GNU General Public License v3.0 or later](LICENSE).

- Speech by [Kokoro-82M](https://huggingface.co/hexgrad/Kokoro-82M) (hexgrad), through the
  [`kokoro`](https://pypi.org/project/kokoro/) package.
- Optional engine [Paradee-8M](https://github.com/sahilmahendrakar/paradee) (Sahil
  Mahendrakar), code and weights under the Apache License 2.0.
- Optional engine [Pocket TTS](https://github.com/kyutai-labs/pocket-tts) (Kyutai): code
  under the MIT License, weights under [CC BY 4.0](https://huggingface.co/kyutai/pocket-tts)
  ([arXiv:2509.06926](https://arxiv.org/abs/2509.06926)). Its voices come from recordings
  under CC0 or CC BY 4.0 (VCTK, Alba MacKenna and others, see
  [kyutai/tts-voices](https://huggingface.co/kyutai/tts-voices)). The gated cloning
  weights forbid voice cloning without explicit and lawful consent and presenting
  generated speech as genuine recordings of real people.
- OCR by [EasyOCR](https://github.com/JaidedAI/EasyOCR); sentence splitting by
  [NLTK](https://www.nltk.org/); GUI with [Qt for Python](https://doc.qt.io/qtforpython-6/).
- Bundled fonts [Literata](https://github.com/googlefonts/literata) and
  [Atkinson Hyperlegible Next](https://www.brailleinstitute.org/freefont/) are under the
  SIL Open Font License 1.1; see
  [`src/kokorodoki/gui/assets/fonts/`](src/kokorodoki/gui/assets/fonts/).
