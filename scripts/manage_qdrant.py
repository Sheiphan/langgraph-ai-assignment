"""
Script to manage documents in the Qdrant database.
Provides options to list, delete specific documents, or clear all documents.
"""

import sys
from src.vector_store import QdrantVectorStore
from config import settings


def list_documents(vector_store):
    """List all documents in the database."""
    print("\n" + "=" * 60)
    print("Documents in Database")
    print("=" * 60)
    
    if not vector_store.collection_exists():
        print("\n❌ Collection does not exist")
        return
    
    sources = vector_store.get_unique_sources()
    
    if not sources:
        print("\n📄 No documents found")
        return
    
    print(f"\n📄 Found {len(sources)} document(s):\n")
    for i, source in enumerate(sources, 1):
        print(f"   {i}. {source}")
        
        # Count chunks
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
    
    print()


def delete_document(vector_store, source_file):
    """Delete a specific document."""
    print(f"\n🗑️  Deleting document: {source_file}")
    
    success = vector_store.delete_documents_by_source(source_file)
    
    if success:
        print(f"✅ Successfully deleted '{source_file}'")
    else:
        print(f"❌ Failed to delete '{source_file}'")
    
    return success


def clear_all_documents(vector_store):
    """Clear all documents from the database."""
    print("\n⚠️  WARNING: This will delete ALL documents from the database!")
    confirm = input("Type 'yes' to confirm: ")
    
    if confirm.lower() != 'yes':
        print("❌ Operation cancelled")
        return False
    
    print("\n🗑️  Clearing all documents...")
    
    success = vector_store.clear_all_documents()
    
    if success:
        print("✅ Successfully cleared all documents")
    else:
        print("❌ Failed to clear documents")
    
    return success


def main():
    """Main function."""
    print("=" * 60)
    print("Qdrant Database Management")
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
        
        # Show menu
        while True:
            print("\n" + "=" * 60)
            print("Options:")
            print("  1. List all documents")
            print("  2. Delete a specific document")
            print("  3. Clear all documents")
            print("  4. Exit")
            print("=" * 60)
            
            choice = input("\nEnter your choice (1-4): ").strip()
            
            if choice == "1":
                list_documents(vector_store)
                
            elif choice == "2":
                list_documents(vector_store)
                sources = vector_store.get_unique_sources()
                
                if not sources:
                    print("\n❌ No documents to delete")
                    continue
                
                print("\nEnter the number of the document to delete (or 'c' to cancel):")
                doc_choice = input("> ").strip()
                
                if doc_choice.lower() == 'c':
                    continue
                
                try:
                    doc_index = int(doc_choice) - 1
                    if 0 <= doc_index < len(sources):
                        delete_document(vector_store, sources[doc_index])
                    else:
                        print("❌ Invalid document number")
                except ValueError:
                    print("❌ Invalid input")
                    
            elif choice == "3":
                clear_all_documents(vector_store)
                
            elif choice == "4":
                print("\n👋 Goodbye!")
                break
                
            else:
                print("❌ Invalid choice. Please enter 1-4.")
        
    except Exception as e:
        print(f"\n❌ Error: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
