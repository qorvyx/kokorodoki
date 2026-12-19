import sys

from kokorodoki.args import Args, parse_args
from kokorodoki.console import init_completer, init_history


def main():
    """Main entry point."""
    args: Args = parse_args()

    if args.gui:
        # The window opens first and loads Kokoro behind a "Loading voice" state
        from kokorodoki.gui import run_gui

        return run_gui(args)

    init_completer()
    init_history(args.history_off)

    from kokorodoki.run import start

    start(args)


if __name__ == "__main__":
    sys.exit(main())
