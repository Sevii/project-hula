"""Compatibility shim -> models.loop30.eval."""

from models.loop30.eval import *  # noqa: F401, F403
from models.loop30.eval import _stratified_sample  # noqa: F401

if __name__ == "__main__":
    from models.loop30.eval import main

    main()
