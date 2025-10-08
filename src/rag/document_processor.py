"""
Document processing pipeline for PDF text extraction, chunking, and embedding generation.

This module provides the DocumentProcessor class which handles:
- PDF text extraction using pypdf
- Text chunking with configurable size and overlap
- Embedding generation using OpenAI
- Metadata tracking for chunks (page number, source file, chunk index)
"""

import hashlib
from pathlib import Path
from typing import List, Optional

from openai import OpenAI
from pypdf import PdfReader

from src.config.settings import settings
from src.core.models import ChunkMetadata, DocumentChunk
from src.core.exceptions import DocumentProcessingError, EmbeddingError
from src.utils.logging_config import get_logger

logger = get_logger("document_processor")


class DocumentProcessor:
    """
    Processes PDF documents for RAG pipeline.
    
    Handles the complete document processing workflow including PDF text extraction,
    intelligent text chunking with overlap, and embedding generation using OpenAI.
    
    Attributes:
        embedding_model: Name of the OpenAI embedding model to use
        chunk_size: Maximum size of text chunks in characters
        chunk_overlap: Number of overlapping characters between chunks
        openai_client: OpenAI client for embedding generation
    """
    
    def __init__(
        self,
        embedding_model: Optional[str] = None,
        chunk_size: Optional[int] = None,
        chunk_overlap: Optional[int] = None
    ):
        """
        Initialize the document processor.
        
        Args:
            embedding_model: OpenAI embedding model name (defaults to config setting)
            chunk_size: Size of text chunks in characters (defaults to config setting)
            chunk_overlap: Overlap between chunks in characters (defaults to config setting)
        """
        self.embedding_model = embedding_model or settings.embedding_model
        self.chunk_size = chunk_size or settings.chunk_size
        self.chunk_overlap = chunk_overlap or settings.chunk_overlap
        self.openai_client = OpenAI(api_key=settings.openai_api_key)
        
        logger.info(
            f"Initialized DocumentProcessor with model={self.embedding_model}, "
            f"chunk_size={self.chunk_size}, overlap={self.chunk_overlap}"
        )
    
    def extract_text_from_pdf(self, pdf_path: str) -> List[tuple[str, int]]:
        """
        Extract text from PDF file with page numbers.
        
        Args:
            pdf_path: Path to the PDF file
            
        Returns:
            List of tuples containing (text, page_number) for each page
            
        Raises:
            FileNotFoundError: If PDF file doesn't exist
            Exception: If PDF cannot be read or parsed
        """
        pdf_file = Path(pdf_path)
        if not pdf_file.exists():
            raise FileNotFoundError(f"PDF file not found: {pdf_path}")
        
        try:
            reader = PdfReader(pdf_path)
            pages_text = []
            
            for page_num, page in enumerate(reader.pages, start=1):
                text = page.extract_text()
                if text.strip():  # Only include pages with actual text
                    pages_text.append((text, page_num))
                    logger.debug(f"Extracted {len(text)} characters from page {page_num}")
            
            logger.info(f"Extracted text from {len(pages_text)} pages in {pdf_path}")
            return pages_text
            
        except Exception as e:
            logger.error(f"Failed to extract text from PDF {pdf_path}: {e}")
            raise
    
    def chunk_text(
        self,
        text: str,
        page_number: int,
        chunk_size: Optional[int] = None,
        chunk_overlap: Optional[int] = None
    ) -> List[tuple[str, int]]:
        """
        Split text into overlapping chunks while respecting sentence boundaries.
        
        Args:
            text: Text to chunk
            page_number: Page number this text came from
            chunk_size: Maximum chunk size (uses instance default if None)
            chunk_overlap: Overlap between chunks (uses instance default if None)
            
        Returns:
            List of tuples containing (chunk_text, page_number)
        """
        chunk_size = chunk_size or self.chunk_size
        chunk_overlap = chunk_overlap or self.chunk_overlap
        
        # Return empty list for empty text
        if not text or not text.strip():
            return []
        
        if len(text) <= chunk_size:
            return [(text, page_number)]
        
        chunks = []
        start = 0
        
        while start < len(text):
            # Calculate end position
            end = start + chunk_size
            
            # If this is not the last chunk, try to break at sentence boundary
            if end < len(text):
                # Look for sentence endings (., !, ?) within the last 100 chars
                search_start = max(start, end - 100)
                sentence_end = max(
                    text.rfind('. ', search_start, end),
                    text.rfind('! ', search_start, end),
                    text.rfind('? ', search_start, end)
                )
                
                # If found a sentence boundary, use it
                if sentence_end > start:
                    end = sentence_end + 1
            
            chunk = text[start:end].strip()
            if chunk:
                chunks.append((chunk, page_number))
            
            # Move start position forward, accounting for overlap
            # Ensure we always make progress to avoid infinite loops
            if end < len(text):
                start = max(start + 1, end - chunk_overlap)
            else:
                start = end
        
        logger.debug(f"Split page {page_number} into {len(chunks)} chunks")
        return chunks
    
    def generate_embeddings(self, texts: List[str]) -> List[List[float]]:
        """
        Generate embeddings for a list of texts using OpenAI.
        
        Args:
            texts: List of text strings to embed
            
        Returns:
            List of embedding vectors (one per input text)
            
        Raises:
            Exception: If embedding generation fails
        """
        if not texts:
            return []
        
        try:
            response = self.openai_client.embeddings.create(
                model=self.embedding_model,
                input=texts
            )
            
            embeddings = [item.embedding for item in response.data]
            logger.info(f"Generated {len(embeddings)} embeddings using {self.embedding_model}")
            return embeddings
            
        except Exception as e:
            logger.error(f"Failed to generate embeddings: {e}")
            raise
    
    def process_pdf(self, pdf_path: str, source_name: Optional[str] = None) -> List[DocumentChunk]:
        """
        Process a PDF file end-to-end: extract, chunk, and embed.
        
        Args:
            pdf_path: Path to the PDF file
            source_name: Optional name for the source (defaults to filename)
            
        Returns:
            List of DocumentChunk objects with text, embeddings, and metadata
            
        Raises:
            FileNotFoundError: If PDF file doesn't exist
            Exception: If processing fails at any stage
        """
        source_name = source_name or Path(pdf_path).name
        logger.info(f"Processing PDF: {pdf_path}")
        
        # Extract text from PDF
        pages_text = self.extract_text_from_pdf(pdf_path)
        
        # Chunk all pages
        all_chunks = []
        for text, page_num in pages_text:
            chunks = self.chunk_text(text, page_num)
            all_chunks.extend(chunks)
        
        total_chunks = len(all_chunks)
        logger.info(f"Created {total_chunks} chunks from {len(pages_text)} pages")
        
        # Generate embeddings for all chunks
        chunk_texts = [chunk[0] for chunk in all_chunks]
        embeddings = self.generate_embeddings(chunk_texts)
        
        # Create DocumentChunk objects with metadata
        document_chunks = []
        for idx, ((chunk_text, page_num), embedding) in enumerate(zip(all_chunks, embeddings)):
            # Generate unique ID based on content hash
            chunk_id = hashlib.md5(f"{source_name}_{idx}_{chunk_text[:50]}".encode()).hexdigest()
            
            metadata = ChunkMetadata(
                source_file=source_name,
                page_number=page_num,
                chunk_index=idx,
                total_chunks=total_chunks
            )
            
            doc_chunk = DocumentChunk(
                id=chunk_id,
                text=chunk_text,
                embedding=embedding,
                metadata=metadata
            )
            document_chunks.append(doc_chunk)
        
        logger.info(f"Successfully processed {pdf_path} into {len(document_chunks)} document chunks")
        return document_chunks
