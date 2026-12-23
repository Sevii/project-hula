"""Compatibility shim -> models.loop30.bench & shared.bench."""

from models.loop30.bench import *  # noqa: F401, F403
from shared.bench import profile_model  # noqa: F401

if __name__ == "__main__":
    from models.loop30.bench import main

    main()
