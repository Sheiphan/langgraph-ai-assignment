# Utility Scripts

This directory contains utility scripts for setting up and managing the AI pipeline.

## Scripts

### create_sample_pdf.py

Creates a sample PDF document about AI and Machine Learning topics for testing the RAG functionality.

**Usage:**
```bash
python scripts/create_sample_pdf.py
```

**Output:**
- Creates `data/sample_document.pdf` (approximately 7-8 KB)
- Contains comprehensive content about AI, ML, RAG, and vector databases

**Requirements:**
- reportlab library (installed via requirements.txt)

### init_qdrant.py

Initializes the Qdrant vector database collection and optionally loads the sample document.

**Usage:**
```bash
# Create collection only
python scripts/init_qdrant.py

# Create collection and load sample document
python scripts/init_qdrant.py --load-sample

# Use custom collection name
python scripts/init_qdrant.py --collection-name my_documents
```

**Options:**
- `--load-sample`: Process and index the sample PDF document
- `--collection-name`: Specify custom collection name (default: "documents")

**What it does:**
1. Checks connection to Qdrant server
2. Creates a collection with proper vector configuration
3. Optionally processes and indexes the sample PDF
4. Reports collection statistics

**Requirements:**
- Qdrant server running (see main README for Docker setup)
- OpenAI API key configured in .env file (for embeddings)
- Sample PDF created (if using --load-sample)

**Example Output:**
```
============================================================
Qdrant Initialization Script
============================================================

Step 1: Checking Qdrant connection...
✓ Successfully connected to Qdrant at localhost:6333

Step 2: Creating collection 'documents'...
✓ Created collection 'documents'
  Vector size: 1536
  Distance metric: COSINE

Step 3: Loading sample document...
Processing sample document: data/sample_document.pdf
  Extracting text from PDF...
  Generating embeddings...
  Storing in Qdrant...
✓ Successfully indexed sample document
  Collection ID: documents
  Total chunks stored: 15

============================================================
✓ Initialization complete!
============================================================

Next steps:
  1. Run the Streamlit app: streamlit run app.py
  2. Try example queries (see README.md)
```

## Troubleshooting

### Qdrant Connection Failed

If you see "Failed to connect to Qdrant", make sure Qdrant is running:

```bash
# Check if Qdrant container is running
docker ps | grep qdrant

# If not running, start it
docker run -d --name qdrant -p 6333:6333 -p 6334:6334 qdrant/qdrant
```

### OpenAI API Error

If you see authentication errors when loading the sample document:

1. Check your `.env` file has `OPENAI_API_KEY` set
2. Verify the API key is valid
3. Ensure you have credits in your OpenAI account

### Sample PDF Not Found

If `init_qdrant.py --load-sample` fails with "Sample PDF not found":

```bash
# Create the sample PDF first
python scripts/create_sample_pdf.py
```

## Development

To add new utility scripts:

1. Create a new Python file in this directory
2. Add a shebang line: `#!/usr/bin/env python3`
3. Include a docstring explaining the script's purpose
4. Add usage examples in this README
5. Make the script executable: `chmod +x scripts/your_script.py`
