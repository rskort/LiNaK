"""Entry script for the windowed, portable Studio executable."""

import multiprocessing


if __name__ == "__main__":
    multiprocessing.freeze_support()
    from linak.gui.application import main

    raise SystemExit(main())
