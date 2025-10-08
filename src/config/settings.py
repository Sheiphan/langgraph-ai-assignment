"""
Centralized configuration management using Pydantic.
Loads environment variables and provides type-safe access to configuration.
"""

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings loaded from environment variables."""
    
    # API Keys
    openai_api_key: str = Field(..., description="OpenAI API key for LLM and embeddings")
    openweather_api_key: str = Field(..., description="OpenWeatherMap API key")
    langchain_api_key: str = Field(..., description="LangSmith API key for monitoring")
    
    # LangSmith Configuration
    langchain_tracing_v2: bool = Field(default=True, description="Enable LangSmith tracing")
    langchain_project: str = Field(default="ai-pipeline-langgraph", description="LangSmith project name")
    
    # Qdrant Configuration
    qdrant_host: str = Field(default="localhost", description="Qdrant server host")
    qdrant_port: int = Field(default=6333, description="Qdrant server port")
    
    # Model Configuration
    llm_model: str = Field(default="gpt-4-turbo-preview", description="LLM model to use")
    embedding_model: str = Field(default="text-embedding-ada-002", description="Embedding model to use")
    temperature: float = Field(default=0.7, ge=0.0, le=2.0, description="LLM temperature")
    
    # RAG Configuration
    chunk_size: int = Field(default=1000, gt=0, description="Text chunk size for document processing")
    chunk_overlap: int = Field(default=200, ge=0, description="Overlap between text chunks")
    top_k_results: int = Field(default=5, gt=0, description="Number of results to retrieve in RAG")
    
    # Logging Configuration
    log_level: str = Field(default="INFO", description="Logging level (DEBUG, INFO, WARNING, ERROR, CRITICAL)")
    
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore"
    )


# Global settings instance
settings = Settings()
