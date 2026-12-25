"""Process memory: RSS readout, the daemon's restart limit, handing memory back"""

import ctypes
import gc
import platform


def parse_rss_mb(status: str) -> float | None:
    """Return VmRSS in MB from a /proc/<pid>/status text"""
    for line in status.splitlines():
        if line.startswith("VmRSS:"):
            parts = line.split()
            if len(parts) >= 2 and parts[1].isdigit():
                return int(parts[1]) / 1024
    return None


def get_rss_mb() -> float | None:
    """Return this process's resident memory in MB, None if unknown"""
    try:
        with open("/proc/self/status", encoding="ascii") as f:
            return parse_rss_mb(f.read())
    except OSError:
        return None


def over_memory_limit(rss_mb: float | None, limit_mb: int) -> bool:
    """Whether rss is known and above a limit; a limit of 0 disables it"""
    return limit_mb > 0 and rss_mb is not None and rss_mb > limit_mb


def restart_argv(
    argv: list[str],
    language: str,
    voice: str,
    speed: float,
    engine: str | None = None,
) -> list[str]:
    """Return argv with the current engine, language, voice and speed, for a restart"""
    options = {"--language", "-l", "--voice", "-v", "--speed", "-s"}
    if engine is not None:
        options.add("--engine")
    kept = []
    skip_value = False
    for arg in argv:
        if skip_value:
            skip_value = False
        elif arg in options:
            skip_value = True
        elif arg.split("=", 1)[0] not in options:
            kept.append(arg)
    settings = ["--language", language, "--voice", voice, "--speed", str(speed)]
    if engine is not None:
        settings = ["--engine", engine, *settings]
    return [*kept, *settings]


_malloc_trim = None


def release_memory() -> None:
    """Give freed memory back to the OS (glibc only, no-op elsewhere)"""
    global _malloc_trim
    gc.collect()
    if platform.system() != "Linux":
        return
    if _malloc_trim is None:
        try:
            _malloc_trim = ctypes.CDLL("libc.so.6").malloc_trim
        except (OSError, AttributeError):
            # Not glibc (e.g. musl)
            _malloc_trim = False
    if _malloc_trim:
        _malloc_trim(0)
