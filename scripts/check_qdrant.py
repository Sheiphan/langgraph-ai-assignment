"""
Script to check what's in the Qdrant database.
"""

from src.vector_store import QdrantVectorStore
from config import settings

def main():
    print("=" * 60)
    print("Qdrant Database Inspection")
    print("=" * 60)
    
    try:
        # Connect to Qdrant
        vector_store = QdrantVectorStore(
            host=settings.qdrant_host,
            port=settings.qdrant_port,
            collection_name=settings.qdrant_collection_name if hasattr(settings, 'qdrant_collection_name') else "documents"
        )
        
        print(f"\n✅ Connected to Qdrant at {settings.qdrant_host}:{settings.qdrant_port}")
        
        # Check if collection exists
        if not vector_store.collection_exists():
            print(f"\n❌ Collection '{vector_store.collection_name}' does not exist")
            return
        
        print(f"\n✅ Collection '{vector_store.collection_name}' exists")
        
        # Get collection info
        info = vector_store.get_collection_info()
        if info:
            print(f"\n📊 Collection Information:")
            print(f"   - Name: {info['name']}")
            print(f"   - Points Count: {info['points_count']}")
            print(f"   - Vectors Count: {info['vectors_count']}")
            print(f"   - Status: {info['status']}")
        
        # Get unique sources
        sources = vector_store.get_unique_sources()
        if sources:
            print(f"\n📄 Documents in database ({len(sources)}):")
            for i, source in enumerate(sources, 1):
                print(f"   {i}. {source}")
                
                # Count chunks for this source
                try:
                    # Scroll through to count chunks from this source
                    chunk_count = 0
                    offset = None
                    
                    while True:
                        records, offset = vector_store.client.scroll(
                            collection_name=vector_store.collection_name,
                            limit=100,
                            offset=offset,
                            with_payload=True,
                            with_vectors=False
                        )
                        
                        for record in records:
                            if record.payload and record.payload.get("source_file") == source:
                                chunk_count += 1
                        
                        if offset is None:
                            break
                    
                    print(f"      └─ {chunk_count} chunks")
                    
                except Exception as e:
                    print(f"      └─ Error counting chunks: {e}")
        else:
            print(f"\n📄 No documents found in database")
        
        # Sample a few points to show structure
        if info and info['points_count'] > 0:
            print(f"\n🔍 Sample Data (first 3 points):")
            try:
                records, _ = vector_store.client.scroll(
                    collection_name=vector_store.collection_name,
                    limit=3,
                    with_payload=True,
                    with_vectors=False
                )
                
                for i, record in enumerate(records, 1):
                    print(f"\n   Point {i}:")
                    print(f"   - ID: {record.id}")
                    if record.payload:
                        print(f"   - Source: {record.payload.get('source_file', 'N/A')}")
                        print(f"   - Page: {record.payload.get('page_number', 'N/A')}")
                        print(f"   - Chunk Index: {record.payload.get('chunk_index', 'N/A')}")
                        text = record.payload.get('text', '')
                        preview = text[:100] + "..." if len(text) > 100 else text
                        print(f"   - Text Preview: {preview}")
                        
            except Exception as e:
                print(f"   Error fetching sample data: {e}")
        
        print("\n" + "=" * 60)
        
    except Exception as e:
        print(f"\n❌ Error: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()
