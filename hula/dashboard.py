"""Compatibility shim -> shared.dashboard."""

from shared.dashboard import *  # noqa: F401, F403

if __name__ == "__main__":
    from shared.dashboard import main

    main()
