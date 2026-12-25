# Changelog

All notable changes to kokorodoki are listed here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow
[Semantic Versioning](https://semver.org/) (still `0.x`: minor versions add features,
patch versions only fix bugs).

## [0.3.0] - 2026-12-25

### Added
- Paradee-8M engine (optional `paradee` extra): `--engine paradee`, `!engine paradee`,
  `doki --engine paradee`, voices as `paradee:<voice>`. American and British English,
  Spanish, French and Hindi, on the CPU, with word timing for the GUI highlight.
- Pocket TTS engine (optional `pocket` extra): `--engine pocket`, 25 voices that read
  English, Spanish, French, Italian, Portuguese and the new languages German (`de`) and
  Dutch (`nl`), on the CPU. `!clone <file> <name>` in the console copies a voice (needs
  Kyutai's gated weights and a Hugging Face token, and asks for the speaker's consent);
  copied voices are `user:<name>`. `--setup --engine pocket` downloads it ahead.
- Engines without their own speed control are time-stretched (pitch kept), and their
  word highlight follows the stretched audio.
- `--list-engines` shows each engine's download size.
- GUI: the voice sheet switches engines (loaded in the background, with the status
  shown; engines not installed are greyed out with the install command, first-download
  sizes are shown). The engine and each engine's language and voice are remembered;
  `--engine` wins. The speed slider says when the audio is stretched.
- GUI: **Your voices** for Pocket TTS, with play and delete, and **Add a voice** from a
  file or a microphone recording, behind a consent box. Without access to Kyutai's
  gated weights it shows the Hugging Face steps; it never stores the token. The first
  Pocket pick asks whether to download the cloning weights so they aren't fetched
  twice, and offers once to delete the copy without cloning.
- About lists the engines' licences (Paradee Apache-2.0; Pocket TTS code MIT, weights
  CC-BY-4.0) and Kyutai's terms for copying a voice.

### Fixed
- Changing the engine stops the reading first and waits while an audio export runs
  (the export is never cut off); the old engine's model is freed in every language.
  If neither the new nor the old engine loads, the error names both and reading
  says no engine is loaded instead of crashing.
- `!voice engine:voice` and `!engine` check the voice or engine before stopping the
  reading; `--voice` is checked against the chosen engine's voices.

### Changed
- The code is now a `kokorodoki` package (`src/kokorodoki/`, GUI in
  `kokorodoki.gui`), and `python -m kokorodoki` works. The commands stay the same; a
  source checkout needs `uv sync` once so they point at the new modules.
- Docs moved to `docs/` (`windows.md`, `srt.md`, `docker.md`, `releasing.md`), sample
  files to `examples/`, the `uv run` wrapper scripts to `scripts/`, and the Docker
  image's `requirements.txt` to `docker/`.
- The time-stretch for engines without a speed control (Pocket TTS) uses WSOLA instead
  of a phase vocoder: sped-up voices no longer sound reverberant, and it starts faster.

## [0.2.0] - 2026-12-19

Everything since 0.1.0: the review fixes and the new Qt GUI.

### Added
- `--version` for `kokorodoki` and `doki`.
- `--max-memory` (daemon, Linux): restart an idle CPU daemon, with the same settings,
  once it uses more than this many MB (default 3000 on CPU, off on GPU).
- `doki --exit` stops reading and shuts the daemon down.
- Without `--voice`, the first voice of the chosen `--language` is used.
- GUI keyboard shortcuts: `Space` play/pause, `←`/`→` back/next sentence, `Ctrl+O` open
  a file.
- Tests (pytest) and lint (ruff) configuration.
- GUI: the word being spoken is highlighted inside the sentence; click a word to read
  from there.
- GUI: save the audio of the current text as a WAV file (`Ctrl+S` or the download
  button), in the background with progress.
- GUI: a spinner over the text while a language loads, an image is read or audio is
  saved; a warning banner when the GPU is full and an image is read on the CPU.
- A project logo, used as the window icon and in the README.

### Changed
- The GUI is rebuilt with Qt (PySide6) as a read-along window. The sentence being
  read sits on a soft band with a marker in the margin, text already read fades, and
  the view follows the voice; scroll away and "Back to sentence N" brings you back.
  A time bar above the controls shows elapsed and estimated total time; click or drag
  it to read from that point. Settings can switch it to one segment per sentence.
- Click a sentence, or a point of the time bar, to read from there.
- The window opens at once and shows "Loading Kokoro…" in the status line while the model loads.
- A voice sheet (the voice chip, or `V`) picks the language and voice, with a search.
- Two themes, Evening (dark, the default) and Morning (light), plus "Match the
  system". `--theme` takes `evening`, `morning` or `system`; the old numbers still
  work (1-4 Evening, 5-7 Morning).
- Settings (`Ctrl+,`): theme, text size, fade text already read, follow the voice
  (all remembered), shortcuts and About with the version.
- New shortcuts: `S` stop, `[`/`]` slower/faster, `E`/`Esc` edit the text or stop
  editing, `V` voice, `F` back to the current sentence, `Ctrl+Shift+O` read an image,
  `Ctrl+Shift+V` paste and replace, `Ctrl+Shift+L` switch theme, `Ctrl+Q` quit.
- Errors such as "No sound output found" show in a banner with "Try again".
- Files and images can be dropped on the window, and an image on the clipboard is
  read with OCR when pasted.
- CustomTkinter and Tk are no longer needed (`python3-tk` can be removed).
- The default daemon port is now `5600` (was `5561`), outside the ports `adb` scans.
- OCR (easyocr) loads only when the first image arrives and runs beside playback, so the
  daemon keeps answering commands while it reads an image.
- Exports to a file are written as they are generated instead of being held in memory.
- On Windows, `pyreadline3` and `pyperclip` are installed by default; the `windows`
  extra is kept for old install commands. Unused dependencies were removed.
- The license is now GPL-3.0-or-later (was GPL-3.0-only).

### Fixed
- Memory no longer grows without bound on CPU while reading long texts; queued audio
  is capped.
- The audio device is released when playback is idle, and opened early with a short
  pad so Bluetooth and sleeping sinks no longer cut the first words.
- A missing audio device is reported with a clear message instead of a crash.
- `doki` prints a clear error when no daemon is listening.
- Docker: the image builds again, the entrypoint runs the image's own Python, and the
  compose files work on SELinux hosts (Fedora).
- `split_by_words` and other review bugs in text splitting and SRT handling.

- The GUI no longer freezes on large texts: sentences are found in one pass, off the
  window's thread.
- Space resumes after a pause instead of typing a space; the text stays locked while
  paused until `E` unlocks it.
- Reading text from an image with a non-ASCII path works on Windows.
- `.srt` files opened in the GUI are read without their numbers and timestamps, and
  the file dialog lists every image type OCR accepts.
- Closing the window while reading no longer waits for the playback to end.
- Changing the voice, language or speed while reading applies from the next sentence,
  and going back replays in the new voice.
- Text from images keeps its lines and paragraphs, and stray OCR specks such as a
  misread quote are dropped. If the GPU runs out of memory, OCR moves to the CPU.
- Blank lines and short lists without punctuation are read as separate sentences;
  wrapped prose and subtitle lines stay joined.
- GUI errors are short, with details only in the terminal.

### Security
- The daemon, which has no authentication, listens on `127.0.0.1` only (was all
  interfaces). Docker publishes its port on `127.0.0.1` only.
- The daemon limits message size (2 MB of text, 20 MB images, 40 megapixels), the
  number of clients at once and queued messages, and how long a client may take to
  send.
- Dependencies with known vulnerabilities were updated, including nltk 3.10.4.

## [0.1.0] - 2026-04-06

The version before this changelog started: console, CLI, daemon with the `doki`
client, a Tkinter GUI, SRT export, OCR of images, Docker and Windows support.

[0.3.0]: https://github.com/qorvyx/kokorodoki/releases/tag/v0.3.0
[0.2.0]: https://github.com/qorvyx/kokorodoki/releases/tag/v0.2.0
[0.1.0]: https://github.com/qorvyx/kokorodoki/releases/tag/v0.1.0
