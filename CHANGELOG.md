# Changelog

All notable changes to kokorodoki are listed here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow
[Semantic Versioning](https://semver.org/) (still `0.x`: minor versions add features,
patch versions only fix bugs).

## [0.2.0] - Unreleased

Everything since 0.1.0, up to the review fixes.

### Added
- `--version` for `kokorodoki` and `doki`.
- `--max-memory` (daemon, Linux): restart an idle CPU daemon, with the same settings,
  once it uses more than this many MB (default 3000 on CPU, off on GPU).
- `doki --exit` stops reading and shuts the daemon down.
- Without `--voice`, the first voice of the chosen `--language` is used.
- GUI keyboard shortcuts: `Space` play/pause, `←`/`→` back/next sentence, `Ctrl+O` open
  a file.
- Tests (pytest) and lint (ruff) configuration.

### Changed
- The GUI is redesigned with CustomTkinter: dark and light themes (`--theme 1-4` dark,
  `5-7` light) and a button to switch them at runtime.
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

[0.2.0]: https://github.com/qorvyx/kokorodoki/compare/v0.1.0...v0.2.0
[0.1.0]: https://github.com/qorvyx/kokorodoki/releases/tag/v0.1.0
