"""Instinct. Evidence-backed modeling decisions."""

__version__ = "0.5.0"

from .critique import reflect
from .memory import ExperimentMemory, Sources, Trial

__all__ = ["ExperimentMemory", "Sources", "Trial", "reflect"]
