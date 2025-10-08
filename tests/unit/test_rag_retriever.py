"""
Unit tests for RAG retrieval system.

Tests the RAGRetriever class including embedding generation,
similarity search, and context building functionality.
"""

import pytest
from unittest.mock import Mock, MagicMock, patch
from typing import List, Dict, Any

from src.rag_retriever import RAGRetriever, RetrievalError
from src.vector_store import QdrantVectorStore
from src.exceptions import VectorStoreError, EmbeddingError, DocumentProcessingError


@pytest.fixture
def mock_vector_store():
    """Create a mock QdrantVectorStore."""
    mock_store = Mock(spec=QdrantVectorStore)
    return mock_store


@pytest.fixture
def mock_openai_client():
    """Create a mock OpenAI client."""
    mock_client = MagicMock()
    return mock_client


@pytest.fixture
def rag_retriever(mock_vector_store, mock_openai_client):
    """Create a RAGRetriever instance with mocked dependencies."""
    with patch('src.rag_retriever.OpenAI', return_value=mock_openai_client):
        retriever = RAGRetriever(
            vector_store=mock_vector_store,
            embedding_model="text-embedding-ada-002",
            openai_api_key="test-key"
        )
    return retriever


@pytest.fixture
def sample_embedding():
    """Sample embedding vector."""
    return [0.1] * 1536  # OpenAI ada-002 dimension


@pytest.fixture
def sample_chunks():
    """Sample retrieved chunks from vector store."""
    return [
        {
            "id": "chunk-1",
            "text": "This is the first relevant chunk about machine learning.",
            "score": 0.95,
            "metadata": {
                "source_file": "ml_guide.pdf",
                "page_number": 1,
                "chunk_index": 0,
                "total_chunks": 10
            }
        },
        {
            "id": "chunk-2",
            "text": "This is the second chunk discussing neural networks.",
            "score": 0.87,
            "metadata": {
                "source_file": "ml_guide.pdf",
                "page_number": 2,
                "chunk_index": 1,
                "total_chunks": 10
            }
        },
        {
            "id": "chunk-3",
            "text": "The third chunk covers deep learning architectures.",
            "score": 0.82,
            "metadata": {
                "source_file": "dl_book.pdf",
                "page_number": 5,
                "chunk_index": 0,
                "total_chunks": 20
            }
        }
    ]


class TestRAGRetrieverInit:
    """Tests for RAGRetriever initialization."""
    
    def test_initialization_success(self, mock_vector_store):
        """Test successful initialization of RAGRetriever."""
        with patch('src.rag_retriever.OpenAI') as mock_openai:
            retriever = RAGRetriever(
                vector_store=mock_vector_store,
                embedding_model="text-embedding-ada-002",
                openai_api_key="test-key"
            )
            
            assert retriever.vector_store == mock_vector_store
            assert retriever.embedding_model == "text-embedding-ada-002"
            mock_openai.assert_called_once_with(api_key="test-key")
    
    def test_initialization_with_custom_model(self, mock_vector_store):
        """Test initialization with custom embedding model."""
        with patch('src.rag_retriever.OpenAI'):
            retriever = RAGRetriever(
                vector_store=mock_vector_store,
                embedding_model="text-embedding-3-large",
                openai_api_key="test-key"
            )
            
            assert retriever.embedding_model == "text-embedding-3-large"


class TestEmbeddingGeneration:
    """Tests for embedding generation."""
    
    def test_generate_embedding_success(self, rag_retriever, sample_embedding):
        """Test successful embedding generation."""
        # Mock OpenAI response
        mock_response = MagicMock()
        mock_response.data = [MagicMock(embedding=sample_embedding)]
        rag_retriever.openai_client.embeddings.create.return_value = mock_response
        
        result = rag_retriever._generate_embedding("test query")
        
        assert result == sample_embedding
        rag_retriever.openai_client.embeddings.create.assert_called_once_with(
            model="text-embedding-ada-002",
            input="test query"
        )
    
    def test_generate_embedding_failure(self, rag_retriever):
        """Test embedding generation failure handling."""
        # Mock OpenAI to raise an exception
        rag_retriever.openai_client.embeddings.create.side_effect = Exception("API error")
        
        with pytest.raises(EmbeddingError, match="Could not generate embedding"):
            rag_retriever._generate_embedding("test query")
    
    def test_generate_embedding_with_long_text(self, rag_retriever, sample_embedding):
        """Test embedding generation with long text."""
        long_text = "word " * 1000
        
        mock_response = MagicMock()
        mock_response.data = [MagicMock(embedding=sample_embedding)]
        rag_retriever.openai_client.embeddings.create.return_value = mock_response
        
        result = rag_retriever._generate_embedding(long_text)
        
        assert result == sample_embedding
        assert rag_retriever.openai_client.embeddings.create.called


class TestRetrieve:
    """Tests for document retrieval."""
    
    def test_retrieve_success(self, rag_retriever, sample_embedding, sample_chunks):
        """Test successful document retrieval."""
        # Mock embedding generation
        mock_response = MagicMock()
        mock_response.data = [MagicMock(embedding=sample_embedding)]
        rag_retriever.openai_client.embeddings.create.return_value = mock_response
        
        # Mock vector store search
        rag_retriever.vector_store.search.return_value = sample_chunks
        
        results = rag_retriever.retrieve("What is machine learning?", top_k=3)
        
        assert len(results) == 3
        assert results == sample_chunks
        rag_retriever.vector_store.search.assert_called_once_with(
            query_embedding=sample_embedding,
            top_k=3,
            score_threshold=None,
            filter_conditions=None
        )
    
    def test_retrieve_with_score_threshold(self, rag_retriever, sample_embedding, sample_chunks):
        """Test retrieval with score threshold."""
        mock_response = MagicMock()
        mock_response.data = [MagicMock(embedding=sample_embedding)]
        rag_retriever.openai_client.embeddings.create.return_value = mock_response
        
        rag_retriever.vector_store.search.return_value = sample_chunks[:2]
        
        results = rag_retriever.retrieve(
            "What is machine learning?",
            top_k=5,
            score_threshold=0.85
        )
        
        assert len(results) == 2
        rag_retriever.vector_store.search.assert_called_once_with(
            query_embedding=sample_embedding,
            top_k=5,
            score_threshold=0.85,
            filter_conditions=None
        )
    
    def test_retrieve_with_filters(self, rag_retriever, sample_embedding, sample_chunks):
        """Test retrieval with metadata filters."""
        mock_response = MagicMock()
        mock_response.data = [MagicMock(embedding=sample_embedding)]
        rag_retriever.openai_client.embeddings.create.return_value = mock_response
        
        filtered_chunks = [sample_chunks[0], sample_chunks[1]]
        rag_retriever.vector_store.search.return_value = filtered_chunks
        
        filter_conditions = {"source_file": "ml_guide.pdf"}
        results = rag_retriever.retrieve(
            "What is machine learning?",
            filter_conditions=filter_conditions
        )
        
        assert len(results) == 2
        rag_retriever.vector_store.search.assert_called_once_with(
            query_embedding=sample_embedding,
            top_k=5,
            score_threshold=None,
            filter_conditions=filter_conditions
        )
    
    def test_retrieve_no_results(self, rag_retriever, sample_embedding):
        """Test retrieval when no results are found."""
        mock_response = MagicMock()
        mock_response.data = [MagicMock(embedding=sample_embedding)]
        rag_retriever.openai_client.embeddings.create.return_value = mock_response
        
        rag_retriever.vector_store.search.return_value = []
        
        results = rag_retriever.retrieve("obscure query")
        
        assert results == []
    
    def test_retrieve_embedding_error(self, rag_retriever):
        """Test retrieval when embedding generation fails."""
        rag_retriever.openai_client.embeddings.create.side_effect = Exception("API error")
        
        with pytest.raises(EmbeddingError):
            rag_retriever.retrieve("test query")
    
    def test_retrieve_vector_store_error(self, rag_retriever, sample_embedding):
        """Test retrieval when vector store search fails."""
        mock_response = MagicMock()
        mock_response.data = [MagicMock(embedding=sample_embedding)]
        rag_retriever.openai_client.embeddings.create.return_value = mock_response
        
        rag_retriever.vector_store.search.side_effect = VectorStoreError("Search failed")
        
        with pytest.raises(RetrievalError, match="Could not retrieve documents"):
            rag_retriever.retrieve("test query")


class TestBuildContext:
    """Tests for context building."""
    
    def test_build_context_with_metadata(self, rag_retriever, sample_chunks):
        """Test context building with metadata included."""
        context = rag_retriever.build_context(sample_chunks, include_metadata=True)
        
        assert "Chunk 1" in context
        assert "ml_guide.pdf" in context
        assert "Page: 1" in context
        assert "Relevance: 0.950" in context
        assert "first relevant chunk" in context
        assert "---" in context  # Separator
        assert "Chunk 2" in context
        assert "Chunk 3" in context
    
    def test_build_context_without_metadata(self, rag_retriever, sample_chunks):
        """Test context building without metadata."""
        context = rag_retriever.build_context(sample_chunks, include_metadata=False)
        
        assert "first relevant chunk" in context
        assert "second chunk" in context
        assert "third chunk" in context
        assert "Chunk 1" not in context
        assert "ml_guide.pdf" not in context
        assert "Page:" not in context
    
    def test_build_context_empty_chunks(self, rag_retriever):
        """Test context building with empty chunk list."""
        context = rag_retriever.build_context([])
        
        assert context == "No relevant information found in the documents."
    
    def test_build_context_with_max_length(self, rag_retriever, sample_chunks):
        """Test context building with maximum length limit."""
        # Set a small max length that should only fit first chunk
        context = rag_retriever.build_context(
            sample_chunks,
            include_metadata=True,
            max_context_length=200
        )
        
        # Should only include first chunk due to length limit
        assert "first relevant chunk" in context
        assert "second chunk" not in context
        assert "third chunk" not in context
    
    def test_build_context_single_chunk(self, rag_retriever, sample_chunks):
        """Test context building with single chunk."""
        context = rag_retriever.build_context([sample_chunks[0]], include_metadata=True)
        
        assert "Chunk 1" in context
        assert "first relevant chunk" in context
        assert "Chunk 2" not in context
    
    def test_build_context_missing_metadata(self, rag_retriever):
        """Test context building with chunks missing metadata."""
        chunks_no_metadata = [
            {
                "id": "chunk-1",
                "text": "Some text without metadata",
                "score": 0.9,
                "metadata": {}
            }
        ]
        
        context = rag_retriever.build_context(chunks_no_metadata, include_metadata=True)
        
        assert "Some text without metadata" in context
        assert "Unknown" in context  # Default source
        assert "?" in context  # Default page


class TestRetrieveAndBuildContext:
    """Tests for combined retrieve and build context method."""
    
    def test_retrieve_and_build_context_success(
        self,
        rag_retriever,
        sample_embedding,
        sample_chunks
    ):
        """Test successful retrieval and context building."""
        # Mock embedding generation
        mock_response = MagicMock()
        mock_response.data = [MagicMock(embedding=sample_embedding)]
        rag_retriever.openai_client.embeddings.create.return_value = mock_response
        
        # Mock vector store search
        rag_retriever.vector_store.search.return_value = sample_chunks
        
        context = rag_retriever.retrieve_and_build_context(
            "What is machine learning?",
            top_k=3,
            include_metadata=True
        )
        
        assert "first relevant chunk" in context
        assert "ml_guide.pdf" in context
        assert len(context) > 0
    
    def test_retrieve_and_build_context_with_options(
        self,
        rag_retriever,
        sample_embedding,
        sample_chunks
    ):
        """Test retrieve and build context with all options."""
        mock_response = MagicMock()
        mock_response.data = [MagicMock(embedding=sample_embedding)]
        rag_retriever.openai_client.embeddings.create.return_value = mock_response
        
        rag_retriever.vector_store.search.return_value = sample_chunks
        
        context = rag_retriever.retrieve_and_build_context(
            "What is machine learning?",
            top_k=5,
            score_threshold=0.8,
            include_metadata=False,
            max_context_length=500
        )
        
        assert len(context) > 0
        assert "ml_guide.pdf" not in context  # No metadata
        rag_retriever.vector_store.search.assert_called_once()
    
    def test_retrieve_and_build_context_no_results(
        self,
        rag_retriever,
        sample_embedding
    ):
        """Test retrieve and build context when no results found."""
        mock_response = MagicMock()
        mock_response.data = [MagicMock(embedding=sample_embedding)]
        rag_retriever.openai_client.embeddings.create.return_value = mock_response
        
        rag_retriever.vector_store.search.return_value = []
        
        context = rag_retriever.retrieve_and_build_context("obscure query")
        
        assert context == "No relevant information found in the documents."
    
    def test_retrieve_and_build_context_error(self, rag_retriever):
        """Test retrieve and build context when retrieval fails."""
        rag_retriever.openai_client.embeddings.create.side_effect = Exception("API error")
        
        with pytest.raises(EmbeddingError):
            rag_retriever.retrieve_and_build_context("test query")
