"""Compatibility entry point for parallel dataset generation.

The implementation lives in :mod:`drl.data_generator`; select the number of
workers there instead of maintaining a second generation pipeline.
"""

from .data_generator import generate_training_dataset, main

__all__ = ["generate_training_dataset"]


if __name__ == "__main__":
    main()
