"""
Core pipeline and orchestration module.

This module contains the main pipeline logic, data models, and exception handling
for the AI pipeline system.
"""

from .pipeline import Pipeline, create_pipeline, run_pipeline
from .models import (
    PipelineState,
    PipelineResult,
    ChunkMetadata,
    DocumentChunk
)
from .exceptions import (
    PipelineError,
    WeatherAPIError,
    DocumentProcessingError,
    VectorStoreError,
    EmbeddingError,
    LLMError,
    RouterError,
    ConfigurationError
)

__all__ = [
    # Pipeline
    "Pipeline",
    "create_pipeline", 
    "run_pipeline",
    # Models
    "PipelineState",
    "PipelineResult",
    "ChunkMetadata",
    "DocumentChunk",
    # Exceptions
    "PipelineError",
    "WeatherAPIError",
    "DocumentProcessingError",
    "VectorStoreError",
    "EmbeddingError",
    "LLMError",
    "RouterError",
    "ConfigurationError"
]
