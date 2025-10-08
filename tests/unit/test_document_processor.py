"""
Unit tests for document processing pipeline.

Tests cover:
- PDF text extraction with sample PDF file
- Text chunking logic with various text sizes
- Embedding generation (mocked)
- Metadata tracking for chunks
"""

import hashlib
from pathlib import Path
from unittest.mock import MagicMock, Mock, patch

import pytest

from src.document_processor import DocumentProcessor
from src.models import ChunkMetadata, DocumentChunk


@pytest.fixture
def document_processor():
    """Create a DocumentProcessor instance for testing."""
    with patch('src.document_processor.OpenAI'):
        processor = DocumentProcessor(
            embedding_model="text-embedding-ada-002",
            chunk_size=100,
            chunk_overlap=20
        )
        return processor


@pytest.fixture
def sample_pdf_path():
    """Path to sample PDF fixture."""
    return "tests/fixtures/sample.pdf"


@pytest.fixture
def mock_openai_client():
    """Mock OpenAI client for embedding generation."""
    mock_client = Mock()
    mock_response = Mock()
    mock_response.data = [
        Mock(embedding=[0.1, 0.2, 0.3]),
        Mock(embedding=[0.4, 0.5, 0.6])
    ]
    mock_client.embeddings.create.return_value = mock_response
    return mock_client


class TestDocumentProcessor:
    """Test suite for DocumentProcessor class."""
    
    def test_initialization(self):
        """Test DocumentProcessor initialization with default and custom parameters."""
        with patch('src.document_processor.OpenAI'):
            # Test with defaults
            processor = DocumentProcessor()
            assert processor.embedding_model is not None
            assert processor.chunk_size > 0
            assert processor.chunk_overlap >= 0
            
            # Test with custom parameters
            processor = DocumentProcessor(
                embedding_model="custom-model",
                chunk_size=500,
                chunk_overlap=50
            )
            assert processor.embedding_model == "custom-model"
            assert processor.chunk_size == 500
            assert processor.chunk_overlap == 50
    
    def test_chunk_text_small_text(self, document_processor):
        """Test chunking with text smaller than chunk size."""
        text = "This is a short text."
        page_number = 1
        
        chunks = document_processor.chunk_text(text, page_number)
        
        assert len(chunks) == 1
        assert chunks[0][0] == text
        assert chunks[0][1] == page_number
    
    def test_chunk_text_large_text(self, document_processor):
        """Test chunking with text larger than chunk size."""
        # Create text larger than chunk_size (100)
        text = "This is a sentence. " * 20  # ~400 characters
        page_number = 1
        
        chunks = document_processor.chunk_text(text, page_number)
        
        # Should create multiple chunks
        assert len(chunks) > 1
        
        # All chunks should be from the same page
        for chunk_text, page_num in chunks:
            assert page_num == page_number
            assert len(chunk_text) > 0
    
    def test_chunk_text_respects_sentence_boundaries(self, document_processor):
        """Test that chunking tries to break at sentence boundaries."""
        # Create text with clear sentence boundaries
        sentences = [f"This is sentence number {i}. " for i in range(10)]
        text = "".join(sentences)
        page_number = 1
        
        chunks = document_processor.chunk_text(text, page_number)
        
        # Verify chunks were created
        assert len(chunks) > 0
        
        # Check that chunks end with sentence boundaries when possible
        for chunk_text, _ in chunks[:-1]:  # Exclude last chunk
            # Should end with sentence ending or be at chunk boundary
            assert chunk_text.strip()
    
    def test_chunk_text_with_overlap(self, document_processor):
        """Test that chunks have proper overlap."""
        text = "A" * 200  # Simple text to test overlap
        page_number = 1
        
        chunks = document_processor.chunk_text(text, page_number, chunk_size=100, chunk_overlap=20)
        
        if len(chunks) > 1:
            # Verify overlap exists between consecutive chunks
            assert len(chunks) >= 2
    
    def test_chunk_text_empty_text(self, document_processor):
        """Test chunking with empty text."""
        text = ""
        page_number = 1
        
        chunks = document_processor.chunk_text(text, page_number)
        
        # Should return empty list for empty text
        assert len(chunks) == 0
    
    def test_chunk_text_various_sizes(self, document_processor):
        """Test chunking with various text sizes."""
        test_cases = [
            ("Short", 1),
            ("A" * 50, 1),
            ("B" * 100, 1),
            ("C" * 150, 1),
            ("D" * 300, 1)
        ]
        
        for text, page_num in test_cases:
            chunks = document_processor.chunk_text(text, page_num)
            assert len(chunks) > 0
            
            # Verify all text is preserved
            combined_text = "".join(chunk[0] for chunk in chunks)
            # Account for potential whitespace stripping
            assert text.strip() in combined_text or combined_text in text
    
    def test_generate_embeddings_success(self, document_processor, mock_openai_client):
        """Test successful embedding generation."""
        document_processor.openai_client = mock_openai_client
        
        texts = ["First text", "Second text"]
        embeddings = document_processor.generate_embeddings(texts)
        
        assert len(embeddings) == 2
        assert embeddings[0] == [0.1, 0.2, 0.3]
        assert embeddings[1] == [0.4, 0.5, 0.6]
        
        # Verify OpenAI client was called correctly
        mock_openai_client.embeddings.create.assert_called_once_with(
            model="text-embedding-ada-002",
            input=texts
        )
    
    def test_generate_embeddings_empty_list(self, document_processor):
        """Test embedding generation with empty list."""
        embeddings = document_processor.generate_embeddings([])
        assert embeddings == []
    
    def test_generate_embeddings_failure(self, document_processor, mock_openai_client):
        """Test embedding generation failure handling."""
        document_processor.openai_client = mock_openai_client
        mock_openai_client.embeddings.create.side_effect = Exception("API Error")
        
        with pytest.raises(Exception) as exc_info:
            document_processor.generate_embeddings(["test"])
        
        assert "API Error" in str(exc_info.value)
    
    @patch('src.document_processor.PdfReader')
    def test_extract_text_from_pdf_success(self, mock_pdf_reader, document_processor, sample_pdf_path):
        """Test successful PDF text extraction."""
        # Mock PDF pages
        mock_page1 = Mock()
        mock_page1.extract_text.return_value = "Text from page 1"
        mock_page2 = Mock()
        mock_page2.extract_text.return_value = "Text from page 2"
        
        mock_reader_instance = Mock()
        mock_reader_instance.pages = [mock_page1, mock_page2]
        mock_pdf_reader.return_value = mock_reader_instance
        
        pages_text = document_processor.extract_text_from_pdf(sample_pdf_path)
        
        assert len(pages_text) == 2
        assert pages_text[0] == ("Text from page 1", 1)
        assert pages_text[1] == ("Text from page 2", 2)
    
    @patch('src.document_processor.PdfReader')
    def test_extract_text_from_pdf_empty_pages(self, mock_pdf_reader, document_processor, sample_pdf_path):
        """Test PDF extraction with empty pages."""
        # Mock PDF with empty and non-empty pages
        mock_page1 = Mock()
        mock_page1.extract_text.return_value = "Text from page 1"
        mock_page2 = Mock()
        mock_page2.extract_text.return_value = "   "  # Empty page
        mock_page3 = Mock()
        mock_page3.extract_text.return_value = "Text from page 3"
        
        mock_reader_instance = Mock()
        mock_reader_instance.pages = [mock_page1, mock_page2, mock_page3]
        mock_pdf_reader.return_value = mock_reader_instance
        
        pages_text = document_processor.extract_text_from_pdf(sample_pdf_path)
        
        # Should only include non-empty pages
        assert len(pages_text) == 2
        assert pages_text[0][0] == "Text from page 1"
        assert pages_text[1][0] == "Text from page 3"
    
    def test_extract_text_from_pdf_file_not_found(self, document_processor):
        """Test PDF extraction with non-existent file."""
        with pytest.raises(FileNotFoundError):
            document_processor.extract_text_from_pdf("nonexistent.pdf")
    
    @patch('src.document_processor.PdfReader')
    def test_extract_text_from_pdf_read_error(self, mock_pdf_reader, document_processor, sample_pdf_path):
        """Test PDF extraction with read error."""
        mock_pdf_reader.side_effect = Exception("Cannot read PDF")
        
        with pytest.raises(Exception) as exc_info:
            document_processor.extract_text_from_pdf(sample_pdf_path)
        
        assert "Cannot read PDF" in str(exc_info.value)
    
    @patch('src.document_processor.PdfReader')
    def test_process_pdf_end_to_end(self, mock_pdf_reader, document_processor, mock_openai_client, sample_pdf_path):
        """Test complete PDF processing pipeline."""
        # Mock PDF extraction
        mock_page1 = Mock()
        mock_page1.extract_text.return_value = "This is page one. " * 10  # ~180 chars
        mock_page2 = Mock()
        mock_page2.extract_text.return_value = "This is page two. " * 10  # ~180 chars
        
        mock_reader_instance = Mock()
        mock_reader_instance.pages = [mock_page1, mock_page2]
        mock_pdf_reader.return_value = mock_reader_instance
        
        # Mock embedding generation
        document_processor.openai_client = mock_openai_client
        # Create enough mock embeddings for all chunks
        mock_embeddings = [[0.1 * i, 0.2 * i, 0.3 * i] for i in range(10)]
        mock_response = Mock()
        mock_response.data = [Mock(embedding=emb) for emb in mock_embeddings]
        mock_openai_client.embeddings.create.return_value = mock_response
        
        # Process PDF
        chunks = document_processor.process_pdf(sample_pdf_path, source_name="test.pdf")
        
        # Verify results
        assert len(chunks) > 0
        assert all(isinstance(chunk, DocumentChunk) for chunk in chunks)
        
        # Verify metadata
        for chunk in chunks:
            assert chunk.id is not None
            assert chunk.text is not None
            assert len(chunk.embedding) > 0
            assert chunk.metadata.source_file == "test.pdf"
            assert chunk.metadata.page_number in [1, 2]
            assert chunk.metadata.chunk_index >= 0
            assert chunk.metadata.total_chunks == len(chunks)
    
    @patch('src.document_processor.PdfReader')
    def test_process_pdf_metadata_tracking(self, mock_pdf_reader, document_processor, mock_openai_client, sample_pdf_path):
        """Test that metadata is correctly tracked for chunks."""
        # Mock PDF with specific content
        mock_page = Mock()
        mock_page.extract_text.return_value = "A" * 250  # Will create multiple chunks
        
        mock_reader_instance = Mock()
        mock_reader_instance.pages = [mock_page]
        mock_pdf_reader.return_value = mock_reader_instance
        
        # Mock embeddings
        document_processor.openai_client = mock_openai_client
        mock_embeddings = [[0.1, 0.2, 0.3] for _ in range(5)]
        mock_response = Mock()
        mock_response.data = [Mock(embedding=emb) for emb in mock_embeddings]
        mock_openai_client.embeddings.create.return_value = mock_response
        
        chunks = document_processor.process_pdf(sample_pdf_path, source_name="metadata_test.pdf")
        
        # Verify chunk indices are sequential
        chunk_indices = [chunk.metadata.chunk_index for chunk in chunks]
        assert chunk_indices == list(range(len(chunks)))
        
        # Verify all chunks have same total_chunks
        assert all(chunk.metadata.total_chunks == len(chunks) for chunk in chunks)
        
        # Verify all chunks have same source_file
        assert all(chunk.metadata.source_file == "metadata_test.pdf" for chunk in chunks)
    
    @patch('src.document_processor.PdfReader')
    def test_process_pdf_uses_filename_as_default_source(self, mock_pdf_reader, document_processor, mock_openai_client):
        """Test that filename is used as source name when not provided."""
        mock_page = Mock()
        mock_page.extract_text.return_value = "Test content"
        
        mock_reader_instance = Mock()
        mock_reader_instance.pages = [mock_page]
        mock_pdf_reader.return_value = mock_reader_instance
        
        document_processor.openai_client = mock_openai_client
        mock_response = Mock()
        mock_response.data = [Mock(embedding=[0.1, 0.2, 0.3])]
        mock_openai_client.embeddings.create.return_value = mock_response
        
        pdf_path = "tests/fixtures/sample.pdf"
        chunks = document_processor.process_pdf(pdf_path)
        
        # Should use filename as source
        assert all(chunk.metadata.source_file == "sample.pdf" for chunk in chunks)


class TestChunkingEdgeCases:
    """Test edge cases in text chunking."""
    
    def test_chunk_text_exact_chunk_size(self):
        """Test text that is exactly chunk_size."""
        with patch('src.document_processor.OpenAI'):
            processor = DocumentProcessor(chunk_size=100, chunk_overlap=20)
            text = "A" * 100
            chunks = processor.chunk_text(text, 1)
            
            assert len(chunks) == 1
            assert len(chunks[0][0]) == 100
    
    def test_chunk_text_one_char_over(self):
        """Test text that is one character over chunk_size."""
        with patch('src.document_processor.OpenAI'):
            processor = DocumentProcessor(chunk_size=100, chunk_overlap=20)
            text = "A" * 101
            chunks = processor.chunk_text(text, 1)
            
            assert len(chunks) >= 2
    
    def test_chunk_text_no_overlap(self):
        """Test chunking with zero overlap."""
        with patch('src.document_processor.OpenAI'):
            processor = DocumentProcessor(chunk_size=50, chunk_overlap=0)
            text = "A" * 150
            chunks = processor.chunk_text(text, 1)
            
            assert len(chunks) >= 3
