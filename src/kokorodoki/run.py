import os
import platform
import queue
import socket
import sys
import threading
import time
import warnings

from kokorodoki.config import (
    BIND_HOST,
    CLIENT_TIMEOUT,
    DEFAULT_MAX_MEMORY,
    MAX_CLIENTS,
    MAX_QUEUED_MESSAGES,
    MAX_SPEED,
    MIN_SPEED,
    PROMPT,
    REPO_ID,
    TIMEOUT,
    console,
)

with console.status(
    "[yellow]Initializing Kokoro...[/]",
    spinner="dots",
    spinner_style="yellow",
    speed=0.8,
):
    # Ignoring the following warnings:
    # 1. RNN dropout warning (UserWarning) - Expected behavior when dropout > 0 with num_layers=1
    # 2. weight_norm deprecation (FutureWarning) - Still functional, will update when PyTorch removes it
    # These are safe to suppress as they don't affect model behavior.
    warnings.filterwarnings(
        "ignore",
        message="dropout option adds dropout after all but last recurrent layer",
        category=UserWarning,
        module="torch.nn.modules.rnn",
    )
    warnings.filterwarnings(
        "ignore",
        message=r"`torch\.nn\.utils\.weight_norm` is deprecated",
        category=FutureWarning,
        module="torch.nn.utils.weight_norm",
    )
    from kokoro import KPipeline
console.print("[bold green]Kokoro initialized!")

import nltk

from kokorodoki.args import Args, get_input
from kokorodoki.console import (
    clear_history,
    display_help,
    display_languages,
    display_status,
    display_voices,
    format_status,
)
from kokorodoki.languages import get_language_map, get_voices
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


def load_pipeline(language: str, device: str | None) -> KPipeline:
    """Load Kokoro for a language and make sure nltk can split sentences"""
    pipeline = KPipeline(lang_code=language, repo_id=REPO_ID, device=device)
    ensure_nltk_data()
    return pipeline


def start(args: Args) -> None:
    """Initialize and run"""
    try:
        with console.status(
            "[yellow]Initializing Kokoro pipeline...[/]",
            spinner="dots",
            spinner_style="yellow",
            speed=0.8,
        ):
            # Initialize TTS pipeline
            pipeline = KPipeline(
                lang_code=args.language, repo_id=REPO_ID, device=args.device
            )
        console.print("[bold green]Kokoro pipeline initialized!")

        ensure_nltk_data()

        if args.setup:
            # Pre-download the OCR model, which is otherwise loaded on first use
            OcrReader(args.language).load()
            return
        elif args.daemon:
            run_daemon(
                pipeline,
                args.language,
                args.voice,
                args.speed,
                args.device,
                args.verbose,
                args.port,
                get_max_memory(args.max_memory, pipeline),
            )
        elif args.all_voices and args.input_text:
            run_with_all(
                pipeline, args.language, args.speed, args.verbose, args.input_text
            )
        elif args.input_text and args.is_srt_file:
            run_srt_cli(
                pipeline,
                args.language,
                args.voice,
                args.speed,
                args.verbose,
                args.input_text,  # This contains the SRT file path
                args.output_file,
            )
        elif args.input_text:
            run_cli(
                pipeline,
                args.language,
                args.voice,
                args.speed,
                args.verbose,
                args.input_text,
                args.output_file,
            )
        else:
            run_console(
                pipeline,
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


def get_max_memory(max_memory: int | None, pipeline: KPipeline) -> int:
    """Return the daemon's memory limit in MB, the default only applies on CPU"""
    if max_memory is not None:
        return max_memory
    return DEFAULT_MAX_MEMORY if pipeline.model.device.type == "cpu" else 0


def restart_daemon(server_socket: socket.socket, player: TTSPlayer) -> None:
    """Re-execute the daemon with its arguments and current settings to free memory"""
    server_socket.close()
    sys.stdout.flush()
    argv = restart_argv(sys.argv, player.language, player.voice, player.speed)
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
    # Two generations must never share the pipeline, so there is no time limit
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
    pipeline: KPipeline,
    language: str,
    voice: str,
    speed: float,
    device: str | None,
    verbose: bool,
    port: int,
    max_memory: int,
) -> None:
    """Start daemon mode"""
    current_thread = None
    # A !pause that came while an image was being read, so its text starts paused
    pause_ocr_text = False
    # One image is read at a time and the newest waits; text that comes
    # back is dropped if newer input came
    ocr_job = OcrJob()
    # Only restart once something was read, so a low limit can't loop
    has_spoken = False
    player = TTSPlayer(pipeline, language, voice, speed, verbose)
    image_reader = OcrReader(language)

    if max_memory > 0 and get_rss_mb() is None:
        print("Memory usage can't be read here, --max-memory is ignored.")
        max_memory = 0
    elif max_memory > 0:
        print(f"Restarting when idle above {max_memory} MB")

    def handle_command(cmd: str, arg: str) -> None:
        """Run one !command"""
        nonlocal current_thread, has_spoken, pause_ocr_text
        if cmd == "!lang":
            if player.change_language(arg, device):
                print(f"Language changed to: {player.languages[arg]}")
                image_reader.set_language(arg)
            else:
                print("Invalid language code.")

        elif cmd == "!voice":
            language = player.language
            if player.change_voice(arg, device):
                if player.language != language:
                    print(
                        f"Language changed to {player.languages[player.language]} to match the voice"
                    )
                    image_reader.set_language(player.language)
                print(f"Voice changed to: {arg}")
            else:
                print("Invalid voice.")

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
                    if (
                        has_spoken
                        and idle
                        and over_memory_limit(get_rss_mb(), max_memory)
                    ):
                        print(f"Memory above {max_memory} MB while idle, restarting...")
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
                player.pipeline,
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
    pipeline: KPipeline,
    language: str,
    speed: float,
    verbose: bool,
    input_text: str,
) -> None:
    """Run with all available voices"""
    console.print(
        f"\n[bold blue]Reading with all available {get_language_map()[language]} voices[/]\n"
    )
    target_voices = [voice for voice in get_voices() if voice.startswith(language)]

    player = TTSPlayer(pipeline, language, target_voices[0], speed, verbose)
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
    pipeline: KPipeline,
    language: str,
    voice: str,
    speed: float,
    verbose: bool,
    input_text: str,
    output_file: str | None,
) -> None:
    """Generate audio"""
    player = TTSPlayer(pipeline, language, voice, speed, verbose)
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
    pipeline: KPipeline,
    language: str,
    voice: str,
    speed: float,
    verbose: bool,
    srt_file: str,
    output_file: str | None,
) -> None:
    """Generate timed audio from SRT file"""
    player = TTSPlayer(pipeline, language, voice, speed, verbose)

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
    pipeline: KPipeline,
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

    player = TTSPlayer(pipeline, language, voice, speed, verbose, ctrl_c_off)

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
                    if player.change_language(arg, device):
                        console.print(
                            f"[green]Language changed to:[/] {player.languages[arg]}"
                        )
                    else:
                        console.print("[red]Invalid language code.[/]")
                        display_languages()

                elif cmd == "!voice":
                    language = player.language
                    if player.change_voice(arg, device):
                        if player.language != language:
                            console.print(
                                f"[green]Language changed to {player.languages[player.language]} to match the voice[/]"
                            )
                        console.print(f"[green]Voice changed to:[/] {arg}")
                    else:
                        console.print("[red]Invalid voice.[/]")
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

                elif cmd == "!list_langs":
                    display_languages()

                elif cmd == "!list_voices":
                    display_voices(player.language)

                elif cmd == "!list_all_voices":
                    display_voices()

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
                    display_status(player.language, player.voice, player.speed)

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
