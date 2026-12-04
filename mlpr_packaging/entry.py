"""PyInstaller entry point for both the desktop and its child worker."""

from mlpr_gui.__main__ import main


if __name__ == '__main__':
    raise SystemExit(main())
