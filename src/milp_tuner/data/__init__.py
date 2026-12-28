"""Dataset utilities with lightweight imports."""

from .task_loader import discover_tasks, load_tasks

__all__ = ["extract_metadata", "load_tasks", "discover_tasks"]


def __getattr__(name: str):
    if name == "extract_metadata":
        from .metadata_extractor import extract_metadata
        return extract_metadata
    raise AttributeError(name)
