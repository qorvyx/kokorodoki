import os
import platform
import queue
import socket
import sys
import threading
import time
from collections.abc import Callable

import nltk

from kokorodoki.args import Args, get_input
from kokorodoki.config import (
    BIND_HOST,
    CLIENT_TIMEOUT,
    DEFAULT_MAX_MEMORY,
    MAX_CLIENTS,
    MAX_QUEUED_MESSAGES,
    MAX_SPEED,
    MIN_SPEED,
    PROMPT,
    TIMEOUT,
    console,
)
from kokorodoki.console import (
    clear_history,
    display_engines,
    display_help,
    display_languages,
    display_status,
    display_voices,
    format_status,
)
from kokorodoki.engines import (
    ENGINES,
    Engine,
    consistent_settings,
    engine_problem,
    get_engine,
    parse_voice,
    voice_language,
)
from kokorodoki.languages import get_language_map
from kokorodoki.memory import get_rss_mb, over_memory_limit, restart_argv
from kokorodoki.ocr import OcrJob, OcrReader, OcrResult, ocr_text
from kokorodoki.player import TTSPlayer
from kokorodoki.protocol import (
    MessageTooLarge,
    check_image,
    is_address_in_use,
    is_client_message,
    is_command_message,
    is_spoken_text,
    is_transient_accept_error,
    put_if_room,
    read_client_message,
    run_command_lines,
)
from kokorodoki.text import nltk_data_dir, split_text_to_sentences

# Seconds to wait before accepting again after a passing accept() error
ACCEPT_RETRY_DELAY = 0.5


def status_line(message: str) -> None:
    """Show a loading or download message in the console"""
    console.print(f"[yellow]{message}[/]")


def stop_and_wait(player: TTSPlayer) -> None:
    """Stop the player's last playback and wait for its threads to finish."""
    if player.is_active():
        player.stop_playback(False)
        if not player.wait_until_idle(TIMEOUT):
            console.print(
                "[red]Warning: Threads still active after timeout, proceeding anyway.[/]"
            )


def ensure_nltk_data() -> None:
    """Download the nltk sentence tokenizers if they are missing"""
    data_dir = nltk_data_dir()
    if data_dir:
        # Searched first, so a download there is found next time
        if data_dir not in nltk.data.path:
            nltk.data.path.insert(0, data_dir)
    try:
        nltk.data.find("tokenizers/punkt")
        nltk.data.find("tokenizers/punkt_tab")
    except LookupError:
        with console.status(
            "[yellow]Download nltk tokenizers...[/]",
            spinner="dots",
            spinner_style="yellow",
            speed=0.8,
        ):
            nltk.download("punkt", download_dir=data_dir, quiet=True)
            nltk.download("punkt_tab", download_dir=data_dir, quiet=True)
        console.print("[bold green]Downloading nltk tokenizers finished!")


def load_engine(
    engine_id: str,
    language: str,
    device: str | None,
    on_status=None,
) -> Engine:
    """Load an engine for a language and make sure nltk can split sentences"""
    engine = get_engine(engine_id, device)
    engine.load(language, on_status)
    ensure_nltk_data()
    return engine


def start(args: Args) -> None:
    """Initialize and run"""
    try:
        name = ENGINES[args.engine].name
        with console.status(
            f"[yellow]Initializing {name}...[/]",
            spinner="dots",
            spinner_style="yellow",
            speed=0.8,
        ):
            engine = get_engine(args.engine, args.device)
            engine.load(args.language)
        console.print(f"[bold green]{name} initialized!")

        ensure_nltk_data()

        if args.setup:
            # The voice's files too, for engines that fetch them on first use
            fetch_voice = getattr(engine, "fetch_voice", None)
            if fetch_voice is not None:
                fetch_voice(args.voice)
            # Pre-download the OCR model, which is otherwise loaded on first use
            OcrReader(args.language).load()
            return
        elif args.daemon:
            run_daemon(
                engine,
                args.language,
                args.voice,
                args.speed,
                args.device,
                args.verbose,
                args.port,
                args.max_memory,
            )
        elif args.all_voices and args.input_text:
            run_with_all(
                engine, args.language, args.speed, args.verbose, args.input_text
            )
        elif args.input_text and args.is_srt_file:
            run_srt_cli(
                engine,
                args.language,
                args.voice,
                args.speed,
                args.verbose,
                args.input_text,  # This contains the SRT file path
                args.output_file,
            )
        elif args.input_text:
            run_cli(
                engine,
                args.language,
                args.voice,
                args.speed,
                args.verbose,
                args.input_text,
                args.output_file,
            )
        else:
            run_console(
                engine,
                args.language,
                args.voice,
                args.speed,
                args.verbose,
                args.history_off,
                args.device,
                args.ctrl_c_off,
                PROMPT,
            )
    except KeyboardInterrupt:
        console.print("\n[bold yellow]Terminated[/]")
    except EOFError:
        console.print("\n")
    except Exception as e:
        console.print(f"[bold red]Error:[/] {str(e)}")
        if args.verbose:
            console.print_exception()
        else:
            console.print("[dim]Run with --verbose for the full traceback.[/]")


def voice_target(player: TTSPlayer, arg: str) -> tuple[str, str, str] | None:
    """(engine, voice, language) a voice or engine:voice names, None if that engine has no such voice"""
    engine_id, voice = parse_voice(arg.strip(), player.engine.id)
    if engine_id == player.engine.id:
        found = player.engine.voice_language(voice)
    else:
        found = voice_language(engine_id, voice, player.language)
    return None if found is None else (engine_id, voice, found)


def switch_voice(
    player: TTSPlayer,
    arg: str,
    device: str | None,
    stop: Callable[[], None],
    on_status: Callable[[str], None] | None = None,
) -> bool:
    """Change to a voice given as voice or engine:voice, loading its engine first

    The voice is checked before anything stops; stop() runs only when the
    engine changes.
    """
    target = voice_target(player, arg)
    if target is None:
        return False
    engine_id, voice, language = target
    if engine_id != player.engine.id:
        problem = engine_problem(engine_id)
        if problem is not None:
            raise RuntimeError(problem)
        stop()
        # Straight in the voice's language, so no other model is loaded first
        player.change_engine(engine_id, device, on_status, language, voice)
    return player.change_voice(voice, device, on_status)


def parse_engine_args(arg: str) -> tuple[str, str | None, str | None]:
    """(engine, language, voice) of "!engine <id> [language] [voice]", in any order after the id"""
    parts = arg.split()
    if not parts:
        return "", None, None
    language = voice = None
    for part in parts[1:]:
        if part in get_language_map() and language is None:
            language = part
        else:
            voice = parse_voice(part, parts[0])[1]
    return parts[0], language, voice


def switch_engine(
    player: TTSPlayer,
    engine_id: str,
    device: str | None,
    stop: Callable[[], None],
    on_status: Callable[[str], None] | None = None,
    language: str | None = None,
    voice: str | None = None,
) -> str | None:
    """Change the engine, straight in language and voice when given

    Returns why it can't (checked before stop() runs), else None.
    """
    problem = engine_problem(engine_id)
    if problem is not None:
        return problem
    info = ENGINES[engine_id]
    if language is not None and language not in info.languages:
        name = get_language_map().get(language, language)
        return f"{info.name} doesn't read {name}"
    if voice is not None:
        found = voice_language(engine_id, voice, language)
        if found is None or (language is not None and found != language):
            return f"{info.name} has no voice '{voice}'" + (
                f" for {get_language_map()[language]}" if language else ""
            )
        language = found
    if engine_id != player.engine.id:
        stop()
        player.change_engine(engine_id, device, on_status, language, voice)
        return None
    if language is not None and needs_reload(player, language):
        stop()
    if language is not None and language != player.language:
        player.change_language(language, device, voice, on_status)
    elif voice is not None:
        player.change_voice(voice, device, on_status)
    return None


def needs_reload(player: TTSPlayer, language: str) -> bool:
    """Whether a language change swaps the engine's model (Pocket), which stops the reading"""
    info = ENGINES.get(player.engine.id)
    return info is not None and (
        info.model(language) is not None
        and info.model(language) != info.model(player.language)
    )


def unknown_voice(player: TTSPlayer, arg: str) -> str:
    """Why a voice isn't the engine's: another engine's name hints at engine:voice"""
    engine_id, voice = parse_voice(arg.strip(), player.engine.id)
    if engine_id == player.engine.id:
        owners = [e for e in ENGINES if e != engine_id and voice_language(e, voice)]
        if owners:
            return (
                f"Voice {voice} is a {ENGINES[owners[0]].name} voice; "
                f"use {owners[0]}:{voice}"
            )
    return "Invalid voice."


def parse_clone_args(arg: str) -> tuple[str, str] | None:
    """(file, name) of "!clone <file> <name>"; a file with spaces is quoted"""
    import shlex

    try:
        parts = shlex.split(arg, posix=platform.system() != "Windows")
    except ValueError:
        return None
    if len(parts) < 2:
        return None
    path = " ".join(parts[:-1]).strip("\"'")
    return os.path.expandvars(os.path.expanduser(path)), parts[-1]


def offer_ungated_delete(model: str, ask: Callable[[str], str] = input) -> None:
    """Once the cloning weights are in, offer to delete the ungated copy of the same language"""
    from kokorodoki.engines import pocket

    if not pocket.ungated_cached(model):
        return
    answer = ask(
        f"The {model.title()} weights without cloning ({pocket.DOWNLOAD_MB} MB) are "
        "no longer needed. Delete them? (y/N) "
    )
    if answer.strip().lower() == "y":
        freed = pocket.delete_ungated(model)
        console.print(f"[green]Deleted, {freed // 1_000_000} MB freed[/]")


def clone_voice(
    player: TTSPlayer,
    arg: str,
    stop: Callable[[], None],
    ask: Callable[[str], str] = input,
) -> str | None:
    """Copy a voice for the current engine after the user confirms consent

    Returns the new voice id, None if nothing was made. Checks that need no
    download come first, so without access nothing is fetched.
    """
    engine = player.engine
    if not engine.supports_cloning:
        console.print(
            f"[red]{engine.name} can't copy a voice.[/] Switch first: !engine pocket"
        )
        return None
    parsed = parse_clone_args(arg)
    if parsed is None:
        console.print("[red]Usage:[/] !clone <file> <name>, e.g. !clone me.wav grandpa")
        return None
    path, name = parsed
    # Imported here: the module is loaded already when the engine is Pocket
    from kokorodoki.engines import pocket

    if not getattr(engine, "can_clone", False) and not pocket.has_token():
        console.print(f"[yellow]{pocket.access_steps(False)}[/]")
        return None
    if not os.path.isfile(path):
        console.print(f"[red]No such file:[/] {path}")
        return None
    console.print(f"[bold yellow]Consent:[/] {pocket.CONSENT}")
    answer = ask("Is this your voice, or do you have the speaker's permission? (y/N) ")
    if answer.strip().lower() != "y":
        console.print("[yellow]No voice was made.[/]")
        return None
    if not engine.can_clone:
        model = engine.model_name
        answer = ask(
            f"Copying a voice needs the {model.title()} cloning weights "
            f"({pocket.DOWNLOAD_MB} MB download). Download them now? (y/N) "
        )
        if answer.strip().lower() != "y":
            console.print("[yellow]No voice was made.[/]")
            return None
        stop()
        try:
            with player.infer_lock:
                engine.enable_cloning(status_line)
        except Exception as e:
            console.print(f"[yellow]{e}[/]")
            return None
        offer_ungated_delete(model, ask)
    stop()
    try:
        with console.status("[yellow]Copying the voice...[/]", spinner="dots"):
            # The model isn't thread-safe: no reading runs while it encodes
            with player.infer_lock:
                voice = engine.clone(path, name, player.language, consent=True)
    except Exception as e:
        console.print(f"[red]The voice was not made:[/] {e}")
        return None
    console.print(f"[green]Voice saved:[/] {voice.id}; use it with !voice {voice.id}")
    return voice.id


def get_max_memory(max_memory: int | None, engine: Engine) -> int:
    """Return the daemon's memory limit in MB, the default only applies on CPU"""
    if max_memory is not None:
        return max_memory
    return DEFAULT_MAX_MEMORY if engine.device == "cpu" else 0


def daemon_memory_limit(
    max_memory: int | None, engine: Engine, readable: bool = True
) -> int:
    """The daemon's limit in MB for the engine loaded now, 0 for none"""
    return get_max_memory(max_memory, engine) if readable else 0


def announce_limit(old: int, new: int) -> int:
    """Say when the memory limit starts, changes or ends; return the new one"""
    if new != old:
        if new > 0:
            print(f"Restarting when idle above {new} MB")
        else:
            print("No memory limit on this device")
    return new


def restart_daemon(server_socket: socket.socket, player: TTSPlayer) -> None:
    """Re-execute the daemon with its arguments and current settings to free memory"""
    server_socket.close()
    sys.stdout.flush()
    # Always a set the parser accepts, also with no engine loaded
    engine, language, voice = consistent_settings(
        player.engine.id, player.language, player.voice
    )
    argv = restart_argv(sys.argv, language, voice, player.speed, engine)
    if os.path.basename(argv[0]) == "__main__.py":
        # Started with python -m kokorodoki (the Docker image does this)
        argv = ["-m", "kokorodoki", *argv[1:]]
    os.execv(sys.executable, [sys.executable, *argv])


def speak_thread(
    clipboard_data: str, player: TTSPlayer, start_paused: bool = False
) -> None:
    """Player speak wrapper"""
    try:
        if not player.speak(
            clipboard_data, console_mode=False, start_paused=start_paused
        ):
            print("Playback dropped, waiting for the next message")
    except Exception as e:
        print(f"Error in thread: {str(e)}")


def stop_playback_thread(player: TTSPlayer, thread: threading.Thread | None) -> None:
    """Stop the playback running in thread and wait until it has finished"""
    if thread is None or not thread.is_alive():
        return
    print("Stopping previous playback...")
    player.stop_playback()
    # Two generations must never share the engine, so there is no time limit
    thread.join(TIMEOUT)
    if thread.is_alive():
        print(f"Playback still ending after {TIMEOUT}s, waiting for it...")
    # Short joins keep Ctrl+C responsive on Windows
    while thread.is_alive():
        thread.join(1)


def ocr_image(
    generation: int,
    image_reader: OcrReader,
    image: bytes,
    messages: "queue.Queue[bytes | OcrResult | None]",
) -> None:
    """Read the text of an image and queue it to be spoken"""
    reason = check_image(image)
    if reason is not None:
        print(f"Dropped image: {reason}")
        return
    try:
        results = image_reader.readtext(image)
    except Exception as e:
        print(f"Error reading image: {e}")
        return
    text = ocr_text(results)
    if text:
        messages.put(OcrResult(generation, text))
    else:
        print("No text found in the image")


def read_client(
    conn: socket.socket,
    addr: tuple,
    messages: "queue.Queue[bytes | OcrResult | None]",
    readers: threading.BoundedSemaphore,
) -> None:
    """Read one message in its own thread so a silent client can't block others"""
    try:
        with conn:
            try:
                data = read_client_message(conn, CLIENT_TIMEOUT)
            except MessageTooLarge as e:
                print(f"Dropped {addr}: message {e}")
                return
            except OSError as e:
                print(f"Dropped {addr}: {e}")
                return
    finally:
        readers.release()
    if data is None:
        print(f"Dropped {addr}: no complete message in time")
    elif not is_client_message(data):
        print(f"Dropped {addr}: unrecognized {len(data)}-byte message")
    elif not put_if_room(messages, data, MAX_QUEUED_MESSAGES):
        print(f"Dropped {addr}: too many messages waiting")


def accept_clients(
    server_socket: socket.socket, messages: "queue.Queue[bytes | OcrResult | None]"
) -> None:
    """Accept connections, handing each to a reader thread; None on messages if it can't"""
    readers = threading.BoundedSemaphore(MAX_CLIENTS)
    while True:
        try:
            conn, addr = server_socket.accept()
        except OSError as e:
            if is_transient_accept_error(e):
                print(f"Accepting a connection failed, retrying: {e}")
                time.sleep(ACCEPT_RETRY_DELAY)
                continue
            print(f"Accepting connections failed: {e}")
            messages.put(None)
            return
        if not readers.acquire(blocking=False):
            print(f"Dropped {addr}: too many clients at once")
            conn.close()
            continue
        print(f"Connected by {addr}")
        try:
            threading.Thread(
                target=read_client, args=(conn, addr, messages, readers), daemon=True
            ).start()
        except RuntimeError as e:
            print(f"Dropped {addr}: {e}")
            readers.release()
            conn.close()


def run_daemon(
    engine: Engine,
    language: str,
    voice: str,
    speed: float,
    device: str | None,
    verbose: bool,
    port: int,
    max_memory: int | None,
) -> None:
    """Start daemon mode; max_memory None is the default for the engine's device"""
    current_thread = None
    # A !pause that came while an image was being read, so its text starts paused
    pause_ocr_text = False
    # One image is read at a time and the newest waits; text that comes
    # back is dropped if newer input came
    ocr_job = OcrJob()
    # Only restart once something was read, so a low limit can't loop
    has_spoken = False
    player = TTSPlayer(engine, language, voice, speed, verbose)
    # The player owns the engine: an engine change must free it
    del engine
    image_reader = OcrReader(language)

    readable = get_rss_mb() is not None
    if not readable and get_max_memory(max_memory, player.engine) > 0:
        print("Memory usage can't be read here, --max-memory is ignored.")
    # Decided again after each engine change: a CPU engine needs the guard
    limit = announce_limit(0, daemon_memory_limit(max_memory, player.engine, readable))

    def handle_command(cmd: str, arg: str) -> None:
        """Run one !command"""
        nonlocal current_thread, has_spoken, pause_ocr_text
        if cmd == "!lang":
            if needs_reload(player, arg):
                stop_playback_thread(player, current_thread)
            if player.change_language(arg, device, on_status=print):
                print(f"Language changed to: {player.languages[arg]}")
                image_reader.set_language(arg)
            else:
                print("Invalid language code.")

        elif cmd == "!voice":
            language = player.language
            if switch_voice(
                player,
                arg,
                device,
                lambda: stop_playback_thread(player, current_thread),
                print,
            ):
                if player.language != language:
                    print(
                        f"Language changed to {player.languages[player.language]} to match the voice"
                    )
                    image_reader.set_language(player.language)
                print(f"Voice changed to: {player.voice}")
            else:
                print(unknown_voice(player, arg))

        elif cmd == "!engine":
            language = player.language
            engine_id, new_language, new_voice = parse_engine_args(arg)
            problem = switch_engine(
                player,
                engine_id,
                device,
                lambda: stop_playback_thread(player, current_thread),
                print,
                new_language,
                new_voice,
            )
            if problem is not None:
                print(problem)
                return
            if player.language != language:
                image_reader.set_language(player.language)
            print(f"Engine changed to: {player.engine.name}, voice: {player.voice}")

        elif cmd == "!list_engines":
            display_engines()

        elif cmd == "!clone":
            print("!clone works in the console only: run kokorodoki without --daemon")

        elif cmd == "!speed":
            try:
                new_speed = float(arg)
                if player.change_speed(new_speed):
                    print(f"Speed changed to: {new_speed}")
                else:
                    print(f"Speed must be between {MIN_SPEED} and {MAX_SPEED}")
            except ValueError:
                print("Invalid speed value")

        elif cmd == "!pause":
            player.pause_playback()
            if ocr_job.busy():
                pause_ocr_text = True
        elif cmd == "!resume":
            pause_ocr_text = False
            player.resume_playback()
        elif cmd == "!back":
            player.back_sentence()
        elif cmd == "!next":
            player.skip_sentence()
        elif cmd in ("!stop", "!exit", "!status"):
            # The text of an image being read is dropped too, and a waiting image
            ocr_job.cancel()
            pause_ocr_text = False
            stop_playback_thread(player, current_thread)
            if cmd == "!exit":
                print("Exiting...")
                sys.exit(0)
            if cmd == "!status":
                status_str = format_status(player.language, player.voice, player.speed)
                current_thread = threading.Thread(
                    target=speak_thread,
                    args=(status_str, player),
                )
                current_thread.daemon = True
                current_thread.start()
                has_spoken = True
        else:
            print(f"Unknown command: {cmd}")

    try:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as server_socket:
            # Lets a restarted daemon bind again at once (on Windows it would
            # let other processes take the port)
            if platform.system() != "Windows":
                server_socket.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            server_socket.bind((BIND_HOST, port))
            server_socket.listen(5)
            print(f"Listening on {BIND_HOST}:{port}...")

            # Messages are handled here, one at a time, in arrival order.
            # None means connections can't be accepted anymore. Client
            # messages are capped by put_if_room; None and OCR results never are.
            messages: queue.Queue[bytes | OcrResult | None] = queue.Queue()
            threading.Thread(
                target=accept_clients, args=(server_socket, messages), daemon=True
            ).start()

            while True:
                try:
                    # A timeout keeps Ctrl+C responsive on Windows.
                    data = messages.get(timeout=1)
                except queue.Empty:
                    idle = not ocr_job.busy() and (
                        current_thread is None or not current_thread.is_alive()
                    )
                    limit = announce_limit(
                        limit, daemon_memory_limit(max_memory, player.engine, readable)
                    )
                    if has_spoken and idle and over_memory_limit(get_rss_mb(), limit):
                        print(f"Memory above {limit} MB while idle, restarting...")
                        restart_daemon(server_socket, player)
                    continue
                if data is None:
                    # Exit with an error, so systemd restarts the daemon
                    print("Exiting...")
                    stop_playback_thread(player, current_thread)
                    sys.exit(1)
                start_paused = False
                try:
                    if isinstance(data, OcrResult):
                        # Comes back here, so it keeps its place among messages
                        if not ocr_job.is_current(data):
                            print("Dropped the text of an image: newer input came")
                            continue
                        clipboard_data = data.text
                        start_paused, pause_ocr_text = pause_ocr_text, False
                    elif data.startswith(b"IMAGE:"):
                        # OCR runs aside, so !stop and !pause still work meanwhile;
                        # the text it finds comes back as an OcrResult
                        print(f"Received a {len(data) - 6}-byte image")
                        if ocr_job.busy():
                            print("Reading it after the image being read now")
                        ocr_job.submit(ocr_image, image_reader, data[6:], messages)
                        # A new image starts unpaused, like new text
                        pause_ocr_text = False
                        has_spoken = True
                        continue
                    elif data.startswith(b"TEXT:"):
                        clipboard_data = data[5:].decode(errors="replace")
                    else:
                        clipboard_data = data.decode(errors="replace")
                    # Any text read now wins over an image still being read,
                    # with or without the TEXT: prefix
                    if isinstance(data, bytes) and is_spoken_text(data):
                        ocr_job.cancel()
                        pause_ocr_text = False

                    # Handle commands (clipboard text starting with "!" is read aloud).
                    # A message may hold several commands, one per line, run in order;
                    # one failing doesn't skip the rest.
                    if isinstance(data, bytes) and is_command_message(data):
                        run_command_lines(clipboard_data, handle_command)
                    else:
                        print(f"Received {len(clipboard_data)} characters")
                        stop_playback_thread(player, current_thread)
                        sentences = split_text_to_sentences(
                            clipboard_data, player.nltk_language
                        )
                        current_thread = threading.Thread(
                            target=speak_thread,
                            args=(sentences, player, start_paused),
                        )
                        current_thread.daemon = True
                        current_thread.start()
                        has_spoken = True
                        print("Started new playback thread")
                except Exception as e:
                    # One bad message must not take the daemon down.
                    print(f"Error handling message: {e}")

    except KeyboardInterrupt:
        print("Exiting...")
        if current_thread is not None and current_thread.is_alive():
            player.stop_playback()
            current_thread.join(timeout=1)
        sys.exit()
    except Exception as e:
        print(f"Error: {str(e)}")
        if current_thread is not None and current_thread.is_alive():
            player.stop_playback()
            current_thread.join(timeout=1)
        try:
            if is_address_in_use(e):
                print(f"Error: Port {port} is already in use.")
                print("This could be due to:")
                print("  - Another instance of this program running.")
                print(f"  - A different process using port {port}.")
                print("To resolve this:")
                print(
                    "  - Check for and terminate any other instances of this program."
                )
                print(
                    "  - Alternatively, use a different port with the --port option (e.g., --port 9911)."
                )
            # Spoken with the current language and voice, which match each other
            run_cli(
                player.engine,
                player.language,
                player.voice,
                player.speed,
                False,
                f"Error: {str(e)[:40]}. for more info see logs. Exiting.",
                None,
            )
        except Exception as e:
            pass


def run_with_all(
    engine: Engine,
    language: str,
    speed: float,
    verbose: bool,
    input_text: str,
) -> None:
    """Run with all available voices"""
    console.print(
        f"\n[bold blue]Reading with all available {get_language_map()[language]} voices[/]\n"
    )
    target_voices = [voice.id for voice in engine.voices(language)]

    player = TTSPlayer(engine, language, target_voices[0], speed, verbose)
    sentences = split_text_to_sentences(input_text, player.nltk_language)
    try:
        for voice in target_voices:
            player.change_voice(voice, None)
            console.print(f"[cyan]{voice} speaking:[/] {input_text[:30]}")
            if not player.speak(sentences, console_mode=False):
                sys.exit(1)
    except KeyboardInterrupt:
        console.print("[bold yellow]Exiting...[/]")
        stop_and_wait(player)
        sys.exit()


def run_cli(
    engine: Engine,
    language: str,
    voice: str,
    speed: float,
    verbose: bool,
    input_text: str,
    output_file: str | None,
) -> None:
    """Generate audio"""
    player = TTSPlayer(engine, language, voice, speed, verbose)
    sentences = split_text_to_sentences(input_text, player.nltk_language)
    if output_file is None:
        try:
            with console.status(
                f"[cyan]Speaking:[/] {input_text[:30]}...", spinner_style="cyan"
            ):
                played = player.speak(sentences, console_mode=False)
        except KeyboardInterrupt:
            console.print("[bold yellow]Exiting...[/]")
            stop_and_wait(player)
            sys.exit()
        if not played:
            sys.exit(1)
    elif not player.generate_audio_file(sentences, output_file=output_file):
        sys.exit(1)


def run_srt_cli(
    engine: Engine,
    language: str,
    voice: str,
    speed: float,
    verbose: bool,
    srt_file: str,
    output_file: str | None,
) -> None:
    """Generate timed audio from SRT file"""
    player = TTSPlayer(engine, language, voice, speed, verbose)

    if output_file is None:
        output_file = "srt_output.wav"

    try:
        console.print(f"[cyan]Processing SRT file:[/] {srt_file}")
        if not player.generate_srt_timed_audio(srt_file, output_file=output_file):
            sys.exit(1)
        console.print(f"[bold green]✓ Timed audio saved to:[/] {output_file}")
    except KeyboardInterrupt:
        console.print("[bold yellow]Exiting...[/]")
        sys.exit()
    except Exception as e:
        console.print(f"[bold red]Error processing SRT file:[/] {str(e)}")
        sys.exit(1)


def run_console(
    engine: Engine,
    language: str,
    voice: str,
    speed: float,
    verbose: bool,
    history_off: bool,
    device: str | None,
    ctrl_c_off: bool,
    prompt="> ",
) -> None:
    """Run an interactive TTS session with dynamic settings."""

    player = TTSPlayer(engine, language, voice, speed, verbose, ctrl_c_off)
    # The player owns the engine: an engine change must free it
    del engine

    console.rule("[bold green]Interactive TTS started[/]")
    display_help()

    # Display starting configuration
    console.print("[green]Starting with:[/]")
    console.print(f"  Language: [cyan]{get_language_map()[language]}[/]")
    console.print(f"  Voice: [cyan]{voice}[/]")
    console.print(f"  Speed: [cyan]{speed}[/]")
    while True:
        try:
            user_input = get_input(history_off, prompt)
            if not user_input:
                continue

            # Handle commands
            if user_input.startswith("!"):
                parts = user_input.split(maxsplit=1)
                cmd = parts[0].lower()
                arg = parts[1] if len(parts) > 1 else ""

                if cmd == "!lang":
                    if needs_reload(player, arg):
                        # The model is swapped: the reading stops first, as for !engine
                        stop_and_wait(player)
                    if player.change_language(arg, device, on_status=status_line):
                        console.print(
                            f"[green]Language changed to:[/] {player.languages[arg]}"
                        )
                    else:
                        console.print("[red]Invalid language code.[/]")
                        display_languages()

                elif cmd == "!voice":
                    language = player.language
                    if switch_voice(
                        player, arg, device, lambda: stop_and_wait(player), status_line
                    ):
                        if player.language != language:
                            console.print(
                                f"[green]Language changed to {player.languages[player.language]} to match the voice[/]"
                            )
                        console.print(f"[green]Voice changed to:[/] {player.voice}")
                    else:
                        console.print(f"[red]{unknown_voice(player, arg)}[/]")
                        console.print("Use !list_voices to see options.")

                elif cmd == "!speed":
                    try:
                        new_speed = float(arg)
                        if player.change_speed(new_speed):
                            console.print(f"[green]Speed changed to:[/] {new_speed}")
                        else:
                            console.print(
                                f"[red]Speed must be between {MIN_SPEED} and {MAX_SPEED}[/]"
                            )
                    except ValueError:
                        console.print("[red]Invalid speed value[/]")

                elif cmd in ("!s", "!stop"):
                    player.stop_playback()

                elif cmd in ("!p", "!pause"):
                    player.pause_playback()

                elif cmd in ("!r", "!resume"):
                    player.resume_playback()

                elif cmd in ("!b", "!back"):
                    player.back_sentence()

                elif cmd in ("!n", "!next"):
                    player.skip_sentence()

                elif cmd == "!engine":
                    engine_id, new_language, new_voice = parse_engine_args(arg)
                    problem = engine_problem(engine_id)
                    if problem is None:
                        with console.status(
                            f"[yellow]Loading {ENGINES[engine_id].name}...[/]",
                            spinner="dots",
                            spinner_style="yellow",
                        ):
                            problem = switch_engine(
                                player,
                                engine_id,
                                device,
                                lambda: stop_and_wait(player),
                                None,
                                new_language,
                                new_voice,
                            )
                    if problem is not None:
                        console.print(f"[red]{problem}[/]")
                    else:
                        console.print(
                            f"[green]Engine changed to:[/] {player.engine.name}, "
                            f"voice: {player.voice}"
                        )

                elif cmd == "!list_engines":
                    display_engines()

                elif cmd == "!clone":
                    clone_voice(player, arg, lambda: stop_and_wait(player))

                elif cmd == "!list_langs":
                    display_languages()

                elif cmd == "!list_voices":
                    display_voices(player.language, player.engine.id)

                elif cmd == "!list_all_voices":
                    display_voices(engine_id=player.engine.id)

                elif cmd in ("!help", "!h"):
                    display_help()

                elif cmd in ("!quit", "!q"):
                    console.print("[bold yellow]Exiting...[/]")
                    stop_and_wait(player)
                    break

                elif cmd == "!clear":
                    print("\033[H\033[J", end="")

                elif cmd == "!clear_history":
                    clear_history()

                elif cmd == "!ctrlc":
                    player.ctrlc = not player.ctrlc
                    if player.ctrlc:
                        console.print("[green]Ctrl+C ends the playback")
                    else:
                        console.print("[green]Ctrl+C gives a new line")

                elif cmd == "!status":
                    display_status(
                        player.language, player.voice, player.speed, player.engine.name
                    )

                elif cmd == "!verbose":
                    player.verbose = not player.verbose
                else:
                    console.print(f"[red]Unknown command: {cmd}[/]")
                    console.print("Type !help for available commands.")

                continue

            # Stop if previous playback still running
            stop_and_wait(player)

            sentences = split_text_to_sentences(user_input, player.nltk_language)
            with console.status(
                f"[cyan]Speaking:[/] {user_input[:30]}...", spinner_style="cyan"
            ):
                player.speak(sentences)

        except KeyboardInterrupt:
            if player.ctrlc:
                player.stop_playback(False)
                console.print("\n[bold yellow]Interrupted. Type !q to exit.[/]")
            else:
                player.print_complete = False
                console.print("\n[bold yellow]Type !p to pause.[/]")
        except EOFError:
            console.print("\n[bold yellow]Type !q to exit.[/]")
        except Exception as e:
            console.print(f"[bold red]Error:[/] {str(e)}")
