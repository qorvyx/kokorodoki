"""The Qt window; imported only by --gui, so the CLI never loads Qt"""


def run_gui(args) -> int:
    """Open the window, Kokoro loads behind it"""
    from kokorodoki.gui.window import run_gui as run

    return run(args)
