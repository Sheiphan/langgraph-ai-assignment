"""Custom exception classes for the AI pipeline."""


class PipelineError(Exception):
    """Base exception for all pipeline errors."""
    
    def __init__(self, message: str, user_message: str = None):
        """
        Initialize pipeline error.
        
        Args:
            message: Technical error message for logging
            user_message: User-friendly error message for display
        """
        super().__init__(message)
        self.message = message
        self.user_message = user_message or message


class WeatherAPIError(PipelineError):
    """Exception raised for weather API related errors."""
    
    def __init__(self, message: str, location: str = None):
        user_message = f"Unable to fetch weather data"
        if location:
            user_message += f" for '{location}'"
        user_message += ". Please check the location and try again."
        super().__init__(message, user_message)
        self.location = location


class DocumentProcessingError(PipelineError):
    """Exception raised for document processing errors."""
    
    def __init__(self, message: str, filename: str = None):
        user_message = "Unable to process the document"
        if filename:
            user_message += f" '{filename}'"
        user_message += ". Please ensure it's a valid PDF file."
        super().__init__(message, user_message)
        self.filename = filename


class VectorStoreError(PipelineError):
    """Exception raised for vector database errors."""
    
    def __init__(self, message: str, operation: str = None):
        user_message = "Database operation failed"
        if operation:
            user_message += f" during {operation}"
        user_message += ". Please try again later."
        super().__init__(message, user_message)
        self.operation = operation


class EmbeddingError(PipelineError):
    """Exception raised for embedding generation errors."""
    
    def __init__(self, message: str):
        user_message = "Failed to generate embeddings. Please check your API configuration."
        super().__init__(message, user_message)


class LLMError(PipelineError):
    """Exception raised for LLM processing errors."""
    
    def __init__(self, message: str, retry_count: int = 0):
        user_message = "Failed to generate response from the language model"
        if retry_count > 0:
            user_message += f" after {retry_count} retries"
        user_message += ". Please try again."
        super().__init__(message, user_message)
        self.retry_count = retry_count


class RouterError(PipelineError):
    """Exception raised for query routing errors."""
    
    def __init__(self, message: str):
        user_message = "Unable to determine query type. Please rephrase your question."
        super().__init__(message, user_message)


class ConfigurationError(PipelineError):
    """Exception raised for configuration errors."""
    
    def __init__(self, message: str, missing_config: str = None):
        user_message = "System configuration error"
        if missing_config:
            user_message += f": missing {missing_config}"
        user_message += ". Please contact support."
        super().__init__(message, user_message)
        self.missing_config = missing_config
