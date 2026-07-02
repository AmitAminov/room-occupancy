"""Allow ``python -m room_occupancy`` as an alias for the CLI."""

from room_occupancy.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
