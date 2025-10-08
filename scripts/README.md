# Database Management Scripts

This directory contains utility scripts for managing the Qdrant vector database.

## Available Scripts

### 1. `list_documents.py`
Quick listing of all documents in the database.

```bash
PYTHONPATH=. python scripts/list_documents.py
```

**Output:**
- List of all documents
- Total chunk count

**Use case:** Quick check of what's in the database

---

### 2. `check_qdrant.py`
Detailed database inspection with sample data.

```bash
PYTHONPATH=. python scripts/check_qdrant.py
```

**Output:**
- Connection status
- Collection information (points count, status)
- List of documents with chunk counts per document
- Sample data from first 3 points (ID, source, page, text preview)

**Use case:** Debugging and detailed inspection

---

### 3. `clear_all_documents.py`
Clear all documents from the database.

```bash
# Interactive (asks for confirmation)
PYTHONPATH=. python scripts/clear_all_documents.py

# Force mode (no confirmation)
PYTHONPATH=. python scripts/clear_all_documents.py --force
```

**Output:**
- Shows what will be deleted
- Requires confirmation (unless --force flag is used)
- Clears all documents while preserving collection structure

**Use case:** Clean slate for testing or removing old data

⚠️ **WARNING:** This deletes ALL documents. Use with caution!

---

### 4. `manage_qdrant.py`
Interactive menu-driven database management.

```bash
PYTHONPATH=. python scripts/manage_qdrant.py
```

**Features:**
- List all documents
- Delete specific documents (by selection)
- Clear all documents
- Interactive menu interface

**Use case:** When you need to selectively manage documents

---

### 5. `init_qdrant.py`
Initialize Qdrant collection (if needed).

```bash
PYTHONPATH=. python scripts/init_qdrant.py
```

**Use case:** Setting up the database for the first time

---

## Common Use Cases

### Check what's in the database
```bash
PYTHONPATH=. python scripts/list_documents.py
```

### Remove old test files
```bash
PYTHONPATH=. python scripts/clear_all_documents.py
```

### Inspect database issues
```bash
PYTHONPATH=. python scripts/check_qdrant.py
```

### Selectively delete documents
```bash
PYTHONPATH=. python scripts/manage_qdrant.py
# Then choose option 2
```

## Notes

- All scripts require `PYTHONPATH=.` to run from the project root
- Scripts use configuration from `config.py` (reads from `.env`)
- Qdrant must be running (default: localhost:6333)
- Collection name defaults to "documents"

## Troubleshooting

**Connection Error:**
```
Failed to connect to Qdrant at localhost:6333
```
→ Make sure Qdrant is running: `docker-compose up -d`

**Module Not Found:**
```
ModuleNotFoundError: No module named 'src'
```
→ Run with `PYTHONPATH=.` prefix from project root

**Collection Doesn't Exist:**
```
Collection 'documents' does not exist
```
→ Upload a document through the Streamlit app first, or run `init_qdrant.py`
