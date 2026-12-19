import sys

from input_hander import Args, parse_args
from utils import init_completer, init_history


def main():
    """Main entry point."""
    args: Args = parse_args()

    if args.gui:
        # The window opens first and loads Kokoro behind a "Loading voice" state
        from gui import run_gui

        return run_gui(args)

    init_completer()
    init_history(args.history_off)

    from run import start

    start(args)


if __name__ == "__main__":
    sys.exit(main())
