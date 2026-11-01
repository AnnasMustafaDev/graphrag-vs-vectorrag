"""Importing this package registers every pipeline. Planned next: graph_local, graph_global, ppr."""

from grvr.pipelines import oracle, vector  # noqa: F401
from grvr.pipelines.base import Pipeline, Services, available, get_pipeline

__all__ = ["Pipeline", "Services", "available", "get_pipeline"]
