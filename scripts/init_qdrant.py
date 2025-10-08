#!/usr/bin/env python3
"""
Initialization script to set up Qdrant collection and optionally load sample data.

This script:
1. Connects to Qdrant
2. Creates the documents collection if it doesn't exist
3. Optionally processes and indexes the sample PDF document

Usage:
    python scripts/init_qdrant.py              # Just create collection
    python scripts/init_qdrant.py --load-sample # Create collection and load sample PDF
"""

import argparse
import sys
import os
from pathlib import Path

# Add parent directory to path to import from src
sys.path.insert(0, str(Path(__file__).parent.parent))

from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams
from config import settings
from src.vector_store import QdrantVectorStore
from src.document_processor import DocumentProcessor
from src.exceptions import VectorStoreError, DocumentProcessingError


def check_qdrant_connection():
    """Check if Qdrant is running and accessible."""
    try:
        client = QdrantClient(host=settings.qdrant_host, port=settings.qdrant_port)
        # Try to get collections to verify connection
        client.get_collections()
        print(f"✓ Successfully connected to Qdrant at {settings.qdrant_host}:{settings.qdrant_port}")
        return True
    except Exception as e:
        print(f"✗ Failed to connect to Qdrant: {e}")
        print(f"\nMake sure Qdrant is running:")
        print(f"  docker run -d --name qdrant -p 6333:6333 -p 6334:6334 qdrant/qdrant")
        return False


def create_collection(collection_name: str = "documents"):
    """Create Qdrant collection for document embeddings."""
    try:
        client = QdrantClient(host=settings.qdrant_host, port=settings.qdrant_port)
        
        # Check if collection already exists
        collections = client.get_collections().collections
        collection_names = [col.name for col in collections]
        
        if collection_name in collection_names:
            print(f"ℹ Collection '{collection_name}' already exists")
            
            # Get collection info
            collection_info = client.get_collection(collection_name)
            print(f"  Vector size: {collection_info.config.params.vectors.size}")
            print(f"  Distance metric: {collection_info.config.params.vectors.distance}")
            print(f"  Points count: {collection_info.points_count}")
            return True
        
        # Create new collection
        # Vector size for text-embedding-ada-002 is 1536
        vector_size = 1536
        
        client.create_collection(
            collection_name=collection_name,
            vectors_config=VectorParams(
                size=vector_size,
                distance=Distance.COSINE
            )
        )
        
        print(f"✓ Created collection '{collection_name}'")
        print(f"  Vector size: {vector_size}")
        print(f"  Distance metric: COSINE")
        return True
        
    except Exception as e:
        print(f"✗ Failed to create collection: {e}")
        return False


def load_sample_document():
    """Load and index the sample PDF document."""
    sample_pdf_path = "data/sample_document.pdf"
    
    # Check if sample PDF exists
    if not os.path.exists(sample_pdf_path):
        print(f"\n✗ Sample PDF not found at: {sample_pdf_path}")
        print(f"  Run: python scripts/create_sample_pdf.py")
        return False
    
    print(f"\nProcessing sample document: {sample_pdf_path}")
    
    try:
        # Initialize components
        vector_store = QdrantVectorStore(
            host=settings.qdrant_host,
            port=settings.qdrant_port,
            collection_name="documents"
        )
        
        doc_processor = DocumentProcessor(
            embedding_model=settings.embedding_model,
            vector_store=vector_store,
            chunk_size=settings.chunk_size,
            chunk_overlap=settings.chunk_overlap
        )
        
        # Process the PDF
        print("  Extracting text from PDF...")
        print("  Generating embeddings...")
        print("  Storing in Qdrant...")
        
        collection_id = doc_processor.process_pdf(sample_pdf_path)
        
        print(f"✓ Successfully indexed sample document")
        print(f"  Collection ID: {collection_id}")
        
        # Get collection stats
        client = QdrantClient(host=settings.qdrant_host, port=settings.qdrant_port)
        collection_info = client.get_collection("documents")
        print(f"  Total chunks stored: {collection_info.points_count}")
        
        return True
        
    except DocumentProcessingError as e:
        print(f"✗ Failed to process document: {e}")
        return False
    except VectorStoreError as e:
        print(f"✗ Failed to store embeddings: {e}")
        return False
    except Exception as e:
        print(f"✗ Unexpected error: {e}")
        return False


def main():
    """Main initialization function."""
    parser = argparse.ArgumentParser(
        description="Initialize Qdrant collection for AI pipeline"
    )
    parser.add_argument(
        "--load-sample",
        action="store_true",
        help="Load and index the sample PDF document"
    )
    parser.add_argument(
        "--collection-name",
        default="documents",
        help="Name of the collection to create (default: documents)"
    )
    
    args = parser.parse_args()
    
    print("=" * 60)
    print("Qdrant Initialization Script")
    print("=" * 60)
    print()
    
    # Step 1: Check connection
    print("Step 1: Checking Qdrant connection...")
    if not check_qdrant_connection():
        sys.exit(1)
    print()
    
    # Step 2: Create collection
    print(f"Step 2: Creating collection '{args.collection_name}'...")
    if not create_collection(args.collection_name):
        sys.exit(1)
    print()
    
    # Step 3: Load sample data (optional)
    if args.load_sample:
        print("Step 3: Loading sample document...")
        if not load_sample_document():
            sys.exit(1)
        print()
    
    print("=" * 60)
    print("✓ Initialization complete!")
    print("=" * 60)
    print()
    print("Next steps:")
    print("  1. Run the Streamlit app: streamlit run app.py")
    if not args.load_sample:
        print("  2. Upload a PDF document through the UI")
        print("  3. Ask questions about the document")
    else:
        print("  2. Try example queries (see README.md)")
    print()


if __name__ == "__main__":
    main()
