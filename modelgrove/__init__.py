"""Instinct. Evidence-backed modeling decisions."""
__version__ = "0.4.0"

from .memory import ExperimentMemory, Sources, Trial
from .critique import reflect

__all__ = ["ExperimentMemory", "Sources", "Trial", "reflect"]
