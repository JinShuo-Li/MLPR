import sys


def main():
    if len(sys.argv) > 1 and sys.argv[1] == '--mlpr-worker':
        from .runner import main as run_worker

        return run_worker(sys.argv[2:])
    from .window import main as run_window

    return run_window()


if __name__ == '__main__':
    raise SystemExit(main())
