"""Compatibility shim -> models.loop30.kernels.verify."""

from models.loop30.kernels.verify import *  # noqa: F401, F403

if __name__ == "__main__":
    from models.loop30.kernels.verify import main

    main()
