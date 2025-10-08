"""
Qdrant vector store integration for document embeddings.

This module provides a wrapper around the Qdrant vector database client,
handling collection management, document storage, and similarity search
for the RAG pipeline.
"""

from typing import Any, Dict, List, Optional
from uuid import uuid4

from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams, PointStruct, Filter, FieldCondition, MatchValue
from qdrant_client.http import exceptions as qdrant_exceptions

from src.core.exceptions import VectorStoreError
from src.utils.logging_config import get_logger

logger = get_logger("vector_store")


class ConnectionError(VectorStoreError):
    """Raised when connection to Qdrant fails."""
    pass


class CollectionError(VectorStoreError):
    """Raised when collection operations fail."""
    pass


class QdrantVectorStore:
    """
    Wrapper for Qdrant vector database operations.
    
    Provides methods for creating collections, storing document embeddings,
    and performing similarity search for RAG retrieval.
    
    Attributes:
        client: Qdrant client instance
        collection_name: Name of the collection to use
    """
    
    def __init__(self, host: str, port: int, collection_name: str = "documents"):
        """
        Initialize Qdrant vector store client.
        
        Args:
            host: Qdrant server host address
            port: Qdrant server port number
            collection_name: Name of the collection to use for storage
            
        Raises:
            ConnectionError: If connection to Qdrant server fails
        """
        self.collection_name = collection_name
        
        try:
            self.client = QdrantClient(host=host, port=port)
            # Test connection
            self.client.get_collections()
            logger.info(f"Connected to Qdrant at {host}:{port}")
        except Exception as e:
            logger.error(f"Failed to connect to Qdrant: {e}")
            raise ConnectionError(f"Could not connect to Qdrant at {host}:{port}") from e
    
    def create_collection(self, vector_size: int, distance: Distance = Distance.COSINE) -> None:
        """
        Create a new collection with specified vector configuration.
        
        If the collection already exists, this method will recreate it,
        deleting all existing data.
        
        Args:
            vector_size: Dimension of the embedding vectors (e.g., 1536 for OpenAI ada-002)
            distance: Distance metric to use for similarity (COSINE, EUCLID, or DOT)
            
        Raises:
            CollectionError: If collection creation fails
        """
        try:
            # Check if collection exists
            collections = self.client.get_collections().collections
            collection_exists = any(c.name == self.collection_name for c in collections)
            
            if collection_exists:
                logger.info(f"Collection '{self.collection_name}' already exists, recreating...")
                self.client.delete_collection(collection_name=self.collection_name)
            
            # Create collection with vector configuration
            self.client.create_collection(
                collection_name=self.collection_name,
                vectors_config=VectorParams(
                    size=vector_size,
                    distance=distance
                )
            )
            logger.info(f"Created collection '{self.collection_name}' with vector size {vector_size}")
            
        except qdrant_exceptions.UnexpectedResponse as e:
            logger.error(f"Failed to create collection: {e}")
            raise CollectionError(f"Could not create collection '{self.collection_name}'") from e
    
    def add_documents(
        self,
        embeddings: List[List[float]],
        texts: List[str],
        metadata: List[Dict[str, Any]]
    ) -> List[str]:
        """
        Store document embeddings with metadata in the vector store.
        
        Args:
            embeddings: List of embedding vectors
            texts: List of text chunks corresponding to embeddings
            metadata: List of metadata dictionaries for each chunk
            
        Returns:
            List of generated document IDs
            
        Raises:
            CollectionError: If document addition fails
            ValueError: If input lists have mismatched lengths
        """
        if not (len(embeddings) == len(texts) == len(metadata)):
            raise ValueError(
                f"Mismatched lengths: embeddings={len(embeddings)}, "
                f"texts={len(texts)}, metadata={len(metadata)}"
            )
        
        if not embeddings:
            logger.warning("No documents to add")
            return []
        
        try:
            # Generate unique IDs for each document
            doc_ids = [str(uuid4()) for _ in range(len(embeddings))]
            
            # Create points for Qdrant
            points = []
            for doc_id, embedding, text, meta in zip(doc_ids, embeddings, texts, metadata):
                # Combine text and metadata into payload
                payload = {
                    "text": text,
                    **meta
                }
                
                points.append(
                    PointStruct(
                        id=doc_id,
                        vector=embedding,
                        payload=payload
                    )
                )
            
            # Upload points to collection
            self.client.upsert(
                collection_name=self.collection_name,
                points=points
            )
            
            logger.info(f"Added {len(doc_ids)} documents to collection '{self.collection_name}'")
            return doc_ids
            
        except qdrant_exceptions.UnexpectedResponse as e:
            logger.error(f"Failed to add documents: {e}")
            raise CollectionError(f"Could not add documents to collection '{self.collection_name}'") from e
    
    def search(
        self,
        query_embedding: List[float],
        top_k: int = 5,
        score_threshold: Optional[float] = None,
        filter_conditions: Optional[Dict[str, Any]] = None
    ) -> List[Dict[str, Any]]:
        """
        Perform similarity search for relevant documents.
        
        Args:
            query_embedding: Embedding vector of the query
            top_k: Number of top results to return
            score_threshold: Minimum similarity score threshold (optional)
            filter_conditions: Metadata filters to apply (optional)
            
        Returns:
            List of dictionaries containing:
                - id: Document ID
                - text: Document text
                - score: Similarity score
                - metadata: Document metadata
                
        Raises:
            CollectionError: If search operation fails
        """
        try:
            # Build filter if conditions provided
            query_filter = None
            if filter_conditions:
                query_filter = Filter(
                    must=[
                        FieldCondition(
                            key=key,
                            match=MatchValue(value=value)
                        )
                        for key, value in filter_conditions.items()
                    ]
                )
            
            # Perform search
            search_results = self.client.search(
                collection_name=self.collection_name,
                query_vector=query_embedding,
                limit=top_k,
                score_threshold=score_threshold,
                query_filter=query_filter
            )
            
            # Format results
            results = []
            for result in search_results:
                payload = result.payload or {}
                text = payload.pop("text", "")
                
                results.append({
                    "id": result.id,
                    "text": text,
                    "score": result.score,
                    "metadata": payload
                })
            
            logger.info(f"Found {len(results)} results for query")
            return results
            
        except qdrant_exceptions.UnexpectedResponse as e:
            logger.error(f"Search failed: {e}")
            raise CollectionError(f"Could not search collection '{self.collection_name}'") from e
    
    def collection_exists(self) -> bool:
        """
        Check if the collection exists.
        
        Returns:
            True if collection exists, False otherwise
        """
        try:
            collections = self.client.get_collections().collections
            return any(c.name == self.collection_name for c in collections)
        except Exception as e:
            logger.error(f"Failed to check collection existence: {e}")
            return False
    
    def get_collection_info(self) -> Optional[Dict[str, Any]]:
        """
        Get information about the collection.
        
        Returns:
            Dictionary with collection info or None if collection doesn't exist
        """
        try:
            if not self.collection_exists():
                return None
            
            info = self.client.get_collection(collection_name=self.collection_name)
            return {
                "name": self.collection_name,
                "vectors_count": info.vectors_count,
                "points_count": info.points_count,
                "status": info.status
            }
        except Exception as e:
            logger.error(f"Failed to get collection info: {e}")
            return None
    
    def delete_collection(self) -> bool:
        """
        Delete the collection and all its data.
        
        Returns:
            True if deletion was successful, False otherwise
        """
        try:
            if self.collection_exists():
                self.client.delete_collection(collection_name=self.collection_name)
                logger.info(f"Deleted collection '{self.collection_name}'")
                return True
            else:
                logger.warning(f"Collection '{self.collection_name}' does not exist")
                return False
        except Exception as e:
            logger.error(f"Failed to delete collection: {e}")
            return False
    
    def delete_documents_by_source(self, source_file: str) -> bool:
        """
        Delete all documents from a specific source file.
        
        Args:
            source_file: Name of the source file to delete documents from
            
        Returns:
            True if deletion was successful, False otherwise
        """
        try:
            if not self.collection_exists():
                logger.warning(f"Collection '{self.collection_name}' does not exist")
                return False
            
            # Delete points matching the source file
            self.client.delete(
                collection_name=self.collection_name,
                points_selector=Filter(
                    must=[
                        FieldCondition(
                            key="source_file",
                            match=MatchValue(value=source_file)
                        )
                    ]
                )
            )
            logger.info(f"Deleted all documents from source '{source_file}'")
            return True
            
        except Exception as e:
            logger.error(f"Failed to delete documents from source '{source_file}': {e}")
            return False
    
    def clear_all_documents(self) -> bool:
        """
        Clear all documents from the collection without deleting the collection itself.
        
        Returns:
            True if clearing was successful, False otherwise
        """
        try:
            if not self.collection_exists():
                logger.warning(f"Collection '{self.collection_name}' does not exist")
                return False
            
            # Get collection info to check if there are any points
            info = self.client.get_collection(collection_name=self.collection_name)
            
            if info.points_count == 0:
                logger.info(f"Collection '{self.collection_name}' is already empty")
                return True
            
            # Delete all points by recreating the collection
            vector_size = info.config.params.vectors.size
            distance = info.config.params.vectors.distance
            
            self.client.delete_collection(collection_name=self.collection_name)
            self.client.create_collection(
                collection_name=self.collection_name,
                vectors_config=VectorParams(
                    size=vector_size,
                    distance=distance
                )
            )
            
            logger.info(f"Cleared all documents from collection '{self.collection_name}'")
            return True
            
        except Exception as e:
            logger.error(f"Failed to clear documents: {e}")
            return False
    
    def get_unique_sources(self) -> List[str]:
        """
        Get list of unique source files in the collection.
        
        Returns:
            List of unique source file names
        """
        try:
            if not self.collection_exists():
                return []
            
            # Scroll through all points to collect unique sources
            sources = set()
            offset = None
            
            while True:
                records, offset = self.client.scroll(
                    collection_name=self.collection_name,
                    limit=100,
                    offset=offset,
                    with_payload=True,
                    with_vectors=False
                )
                
                for record in records:
                    if record.payload and "source_file" in record.payload:
                        sources.add(record.payload["source_file"])
                
                if offset is None:
                    break
            
            return sorted(list(sources))
            
        except Exception as e:
            logger.error(f"Failed to get unique sources: {e}")
            return []
