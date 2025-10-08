"""
LangGraph AI Pipeline - Intelligent Query Processing System

This package provides a comprehensive AI pipeline built with LangChain, LangGraph, and LangSmith
that demonstrates modern AI engineering practices. The system provides two core functionalities:

1. **Real-time Weather Queries** - Fetch current weather data for any location
2. **Document Q&A with RAG** - Upload PDF documents and ask questions using Retrieval-Augmented Generation

The pipeline uses an intelligent routing mechanism to automatically determine query intent,
processes data through a Large Language Model, stores embeddings in a vector database,
and provides a user-friendly interface.

Architecture:
- Core: Pipeline orchestration and data models
- Services: External service integrations (weather, LLM)
- RAG: Document processing and retrieval
- Utils: Shared utilities and logging
- Config: Centralized configuration management
"""

# Core pipeline functionality
from .core import (
    Pipeline,
    create_pipeline,
    run_pipeline,
    PipelineState,
    PipelineResult,
    ChunkMetadata,
    DocumentChunk,
    PipelineError,
    WeatherAPIError,
    DocumentProcessingError,
    VectorStoreError,
    EmbeddingError,
    LLMError,
    RouterError,
    ConfigurationError
)

# Service integrations
from .services import (
    WeatherAPIClient,
    LLMProcessor,
    QueryRouter
)
from .services.weather import WeatherData

# RAG functionality
from .rag import (
    DocumentProcessor,
    QdrantVectorStore,
    RAGRetriever
)

# Utilities
from .utils import (
    setup_logging,
    get_logger
)

# Configuration
from .config import (
    Settings,
    settings
)

__version__ = "0.1.0"
__author__ = "AI Pipeline Team"

__all__ = [
    # Core
    "Pipeline",
    "create_pipeline",
    "run_pipeline",
    "PipelineState",
    "PipelineResult",
    "ChunkMetadata",
    "DocumentChunk",
    "WeatherData",
    # Exceptions
    "PipelineError",
    "WeatherAPIError",
    "DocumentProcessingError",
    "VectorStoreError",
    "EmbeddingError",
    "LLMError",
    "RouterError",
    "ConfigurationError",
    # Services
    "WeatherAPIClient",
    "LLMProcessor",
    "QueryRouter",
    # RAG
    "DocumentProcessor",
    "QdrantVectorStore",
    "RAGRetriever",
    # Utils
    "setup_logging",
    "get_logger",
    # Config
    "Settings",
    "settings"
]