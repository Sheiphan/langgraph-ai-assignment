"""
RAG (Retrieval-Augmented Generation) retrieval system.

This module provides functionality for retrieving relevant document chunks
from the vector store and formatting them as context for LLM prompts.
"""

from typing import Any, Dict, List, Optional

from openai import OpenAI

from .vector_store import QdrantVectorStore
from src.core.exceptions import VectorStoreError, EmbeddingError, DocumentProcessingError
from src.utils.logging_config import get_logger

logger = get_logger("rag_retriever")


class RetrievalError(DocumentProcessingError):
    """Raised when document retrieval fails."""
    pass


class RAGRetriever:
    """
    Retrieval system for RAG-based document question answering.
    
    Handles query embedding generation, similarity search in the vector store,
    and context formatting for LLM prompts.
    
    Attributes:
        vector_store: QdrantVectorStore instance for similarity search
        embedding_model: Name of the OpenAI embedding model to use
        openai_client: OpenAI client for embedding generation
    """
    
    def __init__(
        self,
        vector_store: QdrantVectorStore,
        embedding_model: str,
        openai_api_key: str
    ):
        """
        Initialize RAG retriever.
        
        Args:
            vector_store: Configured QdrantVectorStore instance
            embedding_model: Name of the embedding model (e.g., 'text-embedding-ada-002')
            openai_api_key: OpenAI API key for embedding generation
        """
        self.vector_store = vector_store
        self.embedding_model = embedding_model
        self.openai_client = OpenAI(api_key=openai_api_key)
        
        logger.info(f"Initialized RAGRetriever with model '{embedding_model}'")
    
    def _generate_embedding(self, text: str) -> List[float]:
        """
        Generate embedding vector for input text.
        
        Args:
            text: Text to embed
            
        Returns:
            Embedding vector as list of floats
            
        Raises:
            EmbeddingError: If embedding generation fails
        """
        try:
            logger.info(f"[RAG_RETRIEVER] Generating embedding with model: {self.embedding_model}")
            logger.info(f"[RAG_RETRIEVER] Text to embed: {text[:100]}...")
            
            response = self.openai_client.embeddings.create(
                model=self.embedding_model,
                input=text
            )
            embedding = response.data[0].embedding
            
            logger.info(f"[RAG_RETRIEVER] Embedding generated successfully (dimension: {len(embedding)})")
            return embedding
            
        except Exception as e:
            logger.error(f"[RAG_RETRIEVER] Failed to generate embedding: {e}", exc_info=True)
            raise EmbeddingError(f"Could not generate embedding for query") from e
    
    def retrieve(
        self,
        query: str,
        top_k: int = 5,
        score_threshold: Optional[float] = None,
        filter_conditions: Optional[Dict[str, Any]] = None
    ) -> List[Dict[str, Any]]:
        """
        Retrieve top-k relevant document chunks for a query.
        
        Generates an embedding for the query and performs similarity search
        in the vector store to find the most relevant document chunks.
        
        Args:
            query: User's question or search query
            top_k: Number of top results to retrieve (default: 5)
            score_threshold: Minimum similarity score threshold (optional)
            filter_conditions: Metadata filters to apply (optional)
            
        Returns:
            List of dictionaries containing:
                - id: Chunk ID
                - text: Chunk text content
                - score: Similarity score
                - metadata: Chunk metadata (source_file, page_number, etc.)
                
        Raises:
            RetrievalError: If retrieval operation fails
        """
        try:
            # Generate query embedding
            logger.info(f"[RAG_RETRIEVER] Retrieving top-{top_k} chunks for query: '{query[:50]}...'")
            if score_threshold:
                logger.info(f"[RAG_RETRIEVER] Using score threshold: {score_threshold}")
            if filter_conditions:
                logger.info(f"[RAG_RETRIEVER] Applying filters: {filter_conditions}")
            
            query_embedding = self._generate_embedding(query)
            
            # Perform similarity search
            logger.info(f"[RAG_RETRIEVER] Performing similarity search in vector store")
            results = self.vector_store.search(
                query_embedding=query_embedding,
                top_k=top_k,
                score_threshold=score_threshold,
                filter_conditions=filter_conditions
            )
            
            logger.info(f"[RAG_RETRIEVER] Retrieved {len(results)} relevant chunks")
            
            # Log top results summary
            for i, result in enumerate(results[:3], 1):
                score = result.get("score", 0.0)
                text_preview = result.get("text", "")[:80]
                logger.info(f"[RAG_RETRIEVER] Result {i}: score={score:.4f}, text='{text_preview}...'")
            
            return results
            
        except EmbeddingError:
            # Re-raise embedding errors
            raise
        except VectorStoreError as e:
            logger.error(f"[RAG_RETRIEVER] Vector store search failed: {e}")
            raise RetrievalError(f"Could not retrieve documents from vector store") from e
        except Exception as e:
            logger.error(f"[RAG_RETRIEVER] Unexpected error during retrieval: {e}", exc_info=True)
            raise RetrievalError(f"Retrieval operation failed") from e
    
    def build_context(
        self,
        chunks: List[Dict[str, Any]],
        include_metadata: bool = True,
        max_context_length: Optional[int] = None
    ) -> str:
        """
        Format retrieved chunks into context string for LLM prompt.
        
        Combines multiple document chunks into a single formatted string
        that can be included in an LLM prompt. Optionally includes metadata
        for attribution and limits total context length.
        
        Args:
            chunks: List of chunk dictionaries from retrieve() method
            include_metadata: Whether to include source metadata in context
            max_context_length: Maximum character length for context (optional)
            
        Returns:
            Formatted context string ready for LLM prompt
        """
        if not chunks:
            logger.warning("[RAG_RETRIEVER] No chunks provided for context building")
            return "No relevant information found in the documents."
        
        logger.info(f"[RAG_RETRIEVER] Building context from {len(chunks)} chunks")
        if max_context_length:
            logger.info(f"[RAG_RETRIEVER] Max context length: {max_context_length} chars")
        
        context_parts = []
        total_length = 0
        
        for i, chunk in enumerate(chunks, 1):
            text = chunk.get("text", "")
            metadata = chunk.get("metadata", {})
            score = chunk.get("score", 0.0)
            
            # Build chunk section
            if include_metadata:
                source = metadata.get("source_file", "Unknown")
                page = metadata.get("page_number", "?")
                chunk_header = f"[Chunk {i} - Source: {source}, Page: {page}, Relevance: {score:.3f}]\n"
                chunk_text = f"{chunk_header}{text}\n"
            else:
                chunk_text = f"{text}\n"
            
            # Check length limit
            if max_context_length:
                if total_length + len(chunk_text) > max_context_length:
                    logger.info(f"[RAG_RETRIEVER] Reached max context length, including {i-1} of {len(chunks)} chunks")
                    break
            
            context_parts.append(chunk_text)
            total_length += len(chunk_text)
        
        # Join all parts with separator
        context = "\n\n" + "="*50 + "\n\n".join(context_parts)
        
        logger.info(f"[RAG_RETRIEVER] Built context from {len(context_parts)} chunks ({total_length} characters)")
        return context
    
    def retrieve_and_build_context(
        self,
        query: str,
        top_k: int = 5,
        score_threshold: Optional[float] = None,
        include_metadata: bool = True,
        max_context_length: Optional[int] = None
    ) -> str:
        """
        Convenience method to retrieve chunks and build context in one call.
        
        Args:
            query: User's question or search query
            top_k: Number of top results to retrieve
            score_threshold: Minimum similarity score threshold
            include_metadata: Whether to include source metadata in context
            max_context_length: Maximum character length for context
            
        Returns:
            Formatted context string ready for LLM prompt
            
        Raises:
            RetrievalError: If retrieval operation fails
        """
        chunks = self.retrieve(
            query=query,
            top_k=top_k,
            score_threshold=score_threshold
        )
        
        return self.build_context(
            chunks=chunks,
            include_metadata=include_metadata,
            max_context_length=max_context_length
        )
