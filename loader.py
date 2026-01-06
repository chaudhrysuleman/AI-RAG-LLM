from langchain_community.document_loaders import PyPDFLoader

def load_documents(path):
    """Load documents from a PDF file."""
    print(f"Loading documents from {path}...")
    loader = PyPDFLoader(path)
    documents = loader.load()
    return documents