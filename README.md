# RAG Document Retrieval

This project implements a **Retrieval-Augmented Generation (RAG)** pipeline using [LangChain](https://github.com/langchain-ai/langchain). It allows you to query information from a PDF document (`data/catalog.pdf`).

## Key Features

- **Conditional Loading**: The system checks if a vectorstore already exists.
    - **First Run**: Loads the PDF, splits it, creates embeddings, and saves the vectorstore.
    - **Subsequent Runs**: Skips processing and loads the existing vectorstore directly for faster queries.
- **Tech Stack**:
    - **Vector Database**: [Chroma DB](https://www.trychroma.com/) is used to store and retrieve document embeddings efficiently.
    - **LLM**: Uses OpenAI's **gpt-3.5-turbo** for generating answers based on the retrieved context.
- **Modular Design**:
    - `document-retrival.py`: Main execution script.
    - `rag_setup.py`: Configuration and path management.
    - `loader.py`: Handles PDF loading.
    - `spliter.py`: Handles text splitting.
    - `embedding.py`: Handles vectorstore creation and loading.

## Setup

1. **Environment Variables**:
   Create a `.env` file in the root directory and add your OpenAI API key:
   ```env
   OPENAI_API_KEY=your_openai_api_key_here
   ```

2. **Install Dependencies**:
   ```bash
   pip install -r rag-llm/requirements.txt
   ```

3. **Data**:
   Ensure your PDF file is located at `data/catalog.pdf` (relative to the project root).

## How to Run

Execute the main script:
```bash
python rag-llm/document-retrival.py
```

### Changing the Query
Modify the `query` variable in `rag-llm/document-retrival.py`:
```python
query = "your new question here?"
```

### Forcing a Re-load
If you update the PDF document, delete the `data/vectorstore` directory manually to force the script to re-process the file:
```bash
rm -rf data/vectorstore
```
# AI-RAG-LLM
