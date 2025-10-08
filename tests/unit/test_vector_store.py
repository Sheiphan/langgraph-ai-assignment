"""
Unit tests for Qdrant vector store integration.

Tests cover collection management, document storage, similarity search,
and error handling using an in-memory Qdrant client.
"""

import pytest
from unittest.mock import Mock, patch, MagicMock
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, CollectionInfo, CollectionsResponse, VectorParams, CollectionDescription
from qdrant_client.http import exceptions as qdrant_exceptions

from src.vector_store import QdrantVectorStore, CollectionError, ConnectionError
from src.exceptions import VectorStoreError


@pytest.fixture
def mock_qdrant_client():
    """Create a mock Qdrant client for testing."""
    with patch('src.vector_store.QdrantClient') as mock_client_class:
        mock_client = Mock(spec=QdrantClient)
        mock_client_class.return_value = mock_client
        
        # Mock successful connection
        mock_client.get_collections.return_value = CollectionsResponse(collections=[])
        
        yield mock_client


@pytest.fixture
def vector_store(mock_qdrant_client):
    """Create a QdrantVectorStore instance with mocked client."""
    store = QdrantVectorStore(host="localhost", port=6333, collection_name="test_collection")
    return store


class TestQdrantVectorStoreInitialization:
    """Tests for QdrantVectorStore initialization and connection."""
    
    def test_successful_connection(self, mock_qdrant_client):
        """Test successful connection to Qdrant server."""
        store = QdrantVectorStore(host="localhost", port=6333)
        
        assert store.collection_name == "documents"
        assert store.client == mock_qdrant_client
        mock_qdrant_client.get_collections.assert_called_once()
    
    def test_custom_collection_name(self, mock_qdrant_client):
        """Test initialization with custom collection name."""
        store = QdrantVectorStore(
            host="localhost",
            port=6333,
            collection_name="custom_collection"
        )
        
        assert store.collection_name == "custom_collection"
    
    def test_connection_failure(self):
        """Test handling of connection failure."""
        with patch('src.vector_store.QdrantClient') as mock_client_class:
            mock_client = Mock()
            mock_client.get_collections.side_effect = Exception("Connection refused")
            mock_client_class.return_value = mock_client
            
            with pytest.raises(ConnectionError) as exc_info:
                QdrantVectorStore(host="invalid_host", port=9999)
            
            assert "Could not connect to Qdrant" in str(exc_info.value)


class TestCollectionManagement:
    """Tests for collection creation and management."""
    
    def test_create_collection_new(self, vector_store, mock_qdrant_client):
        """Test creating a new collection."""
        # Mock no existing collections
        mock_qdrant_client.get_collections.return_value = CollectionsResponse(collections=[])
        
        vector_store.create_collection(vector_size=1536)
        
        mock_qdrant_client.create_collection.assert_called_once()
        call_args = mock_qdrant_client.create_collection.call_args
        assert call_args.kwargs['collection_name'] == "test_collection"
        assert isinstance(call_args.kwargs['vectors_config'], VectorParams)
    
    def test_create_collection_existing(self, vector_store, mock_qdrant_client):
        """Test recreating an existing collection."""
        # Mock existing collection with proper CollectionDescription
        existing_collection = CollectionDescription(
            name="test_collection"
        )
        mock_qdrant_client.get_collections.return_value = CollectionsResponse(
            collections=[existing_collection]
        )
        
        vector_store.create_collection(vector_size=768)
        
        # Should delete existing collection first
        mock_qdrant_client.delete_collection.assert_called_once_with(
            collection_name="test_collection"
        )
        mock_qdrant_client.create_collection.assert_called_once()
    
    def test_create_collection_with_custom_distance(self, vector_store, mock_qdrant_client):
        """Test creating collection with custom distance metric."""
        mock_qdrant_client.get_collections.return_value = CollectionsResponse(collections=[])
        
        vector_store.create_collection(vector_size=1536, distance=Distance.EUCLID)
        
        call_args = mock_qdrant_client.create_collection.call_args
        vectors_config = call_args.kwargs['vectors_config']
        assert vectors_config.distance == Distance.EUCLID
    
    def test_create_collection_failure(self, vector_store, mock_qdrant_client):
        """Test handling of collection creation failure."""
        mock_qdrant_client.get_collections.return_value = CollectionsResponse(collections=[])
        mock_qdrant_client.create_collection.side_effect = qdrant_exceptions.UnexpectedResponse(
            status_code=500,
            reason_phrase="Internal Server Error",
            content=b"Error",
            headers={}
        )
        
        with pytest.raises(CollectionError) as exc_info:
            vector_store.create_collection(vector_size=1536)
        
        assert "Could not create collection" in str(exc_info.value)
    
    def test_collection_exists_true(self, vector_store, mock_qdrant_client):
        """Test checking if collection exists (positive case)."""
        existing_collection = CollectionDescription(
            name="test_collection"
        )
        mock_qdrant_client.get_collections.return_value = CollectionsResponse(
            collections=[existing_collection]
        )
        
        assert vector_store.collection_exists() is True
    
    def test_collection_exists_false(self, vector_store, mock_qdrant_client):
        """Test checking if collection exists (negative case)."""
        mock_qdrant_client.get_collections.return_value = CollectionsResponse(collections=[])
        
        assert vector_store.collection_exists() is False
    
    def test_get_collection_info(self, vector_store, mock_qdrant_client):
        """Test retrieving collection information."""
        # Mock collection exists
        existing_collection = CollectionDescription(
            name="test_collection"
        )
        mock_qdrant_client.get_collections.return_value = CollectionsResponse(
            collections=[existing_collection]
        )
        
        # Mock collection info
        mock_info = Mock()
        mock_info.vectors_count = 100
        mock_info.points_count = 100
        mock_info.status = "green"
        mock_qdrant_client.get_collection.return_value = mock_info
        
        info = vector_store.get_collection_info()
        
        assert info is not None
        assert info["name"] == "test_collection"
        assert info["vectors_count"] == 100
        assert info["points_count"] == 100
        assert info["status"] == "green"
    
    def test_delete_collection(self, vector_store, mock_qdrant_client):
        """Test deleting a collection."""
        # Mock collection exists
        existing_collection = CollectionDescription(
            name="test_collection"
        )
        mock_qdrant_client.get_collections.return_value = CollectionsResponse(
            collections=[existing_collection]
        )
        
        result = vector_store.delete_collection()
        
        assert result is True
        mock_qdrant_client.delete_collection.assert_called_once_with(
            collection_name="test_collection"
        )


class TestDocumentOperations:
    """Tests for adding documents to the vector store."""
    
    def test_add_documents_success(self, vector_store, mock_qdrant_client):
        """Test successfully adding documents."""
        embeddings = [[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]]
        texts = ["First document", "Second document"]
        metadata = [
            {"source_file": "doc1.pdf", "page_number": 1},
            {"source_file": "doc2.pdf", "page_number": 2}
        ]
        
        doc_ids = vector_store.add_documents(embeddings, texts, metadata)
        
        assert len(doc_ids) == 2
        assert all(isinstance(doc_id, str) for doc_id in doc_ids)
        mock_qdrant_client.upsert.assert_called_once()
        
        # Verify points structure
        call_args = mock_qdrant_client.upsert.call_args
        assert call_args.kwargs['collection_name'] == "test_collection"
        points = call_args.kwargs['points']
        assert len(points) == 2
        assert points[0].payload['text'] == "First document"
        assert points[0].payload['source_file'] == "doc1.pdf"
    
    def test_add_documents_empty_list(self, vector_store, mock_qdrant_client):
        """Test adding empty list of documents."""
        doc_ids = vector_store.add_documents([], [], [])
        
        assert doc_ids == []
        mock_qdrant_client.upsert.assert_not_called()
    
    def test_add_documents_mismatched_lengths(self, vector_store):
        """Test error handling for mismatched input lengths."""
        embeddings = [[0.1, 0.2]]
        texts = ["Document 1", "Document 2"]
        metadata = [{"key": "value"}]
        
        with pytest.raises(ValueError) as exc_info:
            vector_store.add_documents(embeddings, texts, metadata)
        
        assert "Mismatched lengths" in str(exc_info.value)
    
    def test_add_documents_failure(self, vector_store, mock_qdrant_client):
        """Test handling of document addition failure."""
        mock_qdrant_client.upsert.side_effect = qdrant_exceptions.UnexpectedResponse(
            status_code=500,
            reason_phrase="Internal Server Error",
            content=b"Error",
            headers={}
        )
        
        embeddings = [[0.1, 0.2, 0.3]]
        texts = ["Document"]
        metadata = [{"key": "value"}]
        
        with pytest.raises(CollectionError) as exc_info:
            vector_store.add_documents(embeddings, texts, metadata)
        
        assert "Could not add documents" in str(exc_info.value)


class TestSearchOperations:
    """Tests for similarity search operations."""
    
    def test_search_basic(self, vector_store, mock_qdrant_client):
        """Test basic similarity search."""
        # Mock search results
        mock_result1 = Mock()
        mock_result1.id = "doc1"
        mock_result1.score = 0.95
        mock_result1.payload = {
            "text": "Relevant document",
            "source_file": "doc.pdf",
            "page_number": 1
        }
        
        mock_result2 = Mock()
        mock_result2.id = "doc2"
        mock_result2.score = 0.85
        mock_result2.payload = {
            "text": "Another document",
            "source_file": "doc.pdf",
            "page_number": 2
        }
        
        mock_qdrant_client.search.return_value = [mock_result1, mock_result2]
        
        query_embedding = [0.1, 0.2, 0.3]
        results = vector_store.search(query_embedding, top_k=2)
        
        assert len(results) == 2
        assert results[0]["id"] == "doc1"
        assert results[0]["text"] == "Relevant document"
        assert results[0]["score"] == 0.95
        assert results[0]["metadata"]["source_file"] == "doc.pdf"
        
        mock_qdrant_client.search.assert_called_once()
        call_args = mock_qdrant_client.search.call_args
        assert call_args.kwargs['collection_name'] == "test_collection"
        assert call_args.kwargs['limit'] == 2
    
    def test_search_with_score_threshold(self, vector_store, mock_qdrant_client):
        """Test search with score threshold."""
        mock_qdrant_client.search.return_value = []
        
        query_embedding = [0.1, 0.2, 0.3]
        vector_store.search(query_embedding, top_k=5, score_threshold=0.8)
        
        call_args = mock_qdrant_client.search.call_args
        assert call_args.kwargs['score_threshold'] == 0.8
    
    def test_search_with_filters(self, vector_store, mock_qdrant_client):
        """Test search with metadata filters."""
        mock_qdrant_client.search.return_value = []
        
        query_embedding = [0.1, 0.2, 0.3]
        filter_conditions = {"source_file": "specific.pdf"}
        vector_store.search(query_embedding, filter_conditions=filter_conditions)
        
        call_args = mock_qdrant_client.search.call_args
        assert call_args.kwargs['query_filter'] is not None
    
    def test_search_no_results(self, vector_store, mock_qdrant_client):
        """Test search with no results."""
        mock_qdrant_client.search.return_value = []
        
        query_embedding = [0.1, 0.2, 0.3]
        results = vector_store.search(query_embedding)
        
        assert results == []
    
    def test_search_failure(self, vector_store, mock_qdrant_client):
        """Test handling of search failure."""
        mock_qdrant_client.search.side_effect = qdrant_exceptions.UnexpectedResponse(
            status_code=500,
            reason_phrase="Internal Server Error",
            content=b"Error",
            headers={}
        )
        
        query_embedding = [0.1, 0.2, 0.3]
        
        with pytest.raises(CollectionError) as exc_info:
            vector_store.search(query_embedding)
        
        assert "Could not search collection" in str(exc_info.value)
    
    def test_search_result_without_text(self, vector_store, mock_qdrant_client):
        """Test handling search result without text field."""
        mock_result = Mock()
        mock_result.id = "doc1"
        mock_result.score = 0.95
        mock_result.payload = {"source_file": "doc.pdf"}  # No text field
        
        mock_qdrant_client.search.return_value = [mock_result]
        
        query_embedding = [0.1, 0.2, 0.3]
        results = vector_store.search(query_embedding)
        
        assert len(results) == 1
        assert results[0]["text"] == ""  # Should default to empty string
        assert results[0]["metadata"]["source_file"] == "doc.pdf"


class TestErrorHandling:
    """Tests for error handling and edge cases."""
    
    def test_collection_exists_error_handling(self, vector_store, mock_qdrant_client):
        """Test error handling in collection_exists method."""
        mock_qdrant_client.get_collections.side_effect = Exception("Network error")
        
        result = vector_store.collection_exists()
        
        assert result is False
    
    def test_get_collection_info_nonexistent(self, vector_store, mock_qdrant_client):
        """Test getting info for nonexistent collection."""
        mock_qdrant_client.get_collections.return_value = CollectionsResponse(collections=[])
        
        info = vector_store.get_collection_info()
        
        assert info is None
    
    def test_delete_nonexistent_collection(self, vector_store, mock_qdrant_client):
        """Test deleting a collection that doesn't exist."""
        mock_qdrant_client.get_collections.return_value = CollectionsResponse(collections=[])
        
        result = vector_store.delete_collection()
        
        assert result is False
        mock_qdrant_client.delete_collection.assert_not_called()
