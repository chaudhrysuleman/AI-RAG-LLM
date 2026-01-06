from langchain_community.vectorstores import Chroma

def create_vectorstore(documents, embeddings, path):
    """Create and persist a vectorstore from documents."""
    print(f"Creating vectorstore at {path}...")
    vectorstore = Chroma.from_documents(documents=documents, 
                                        embedding=embeddings,
                                        persist_directory=path)
    return vectorstore

def get_vectorstore(embeddings, path):
    """Load an existing vectorstore."""
    print(f"Loading vectorstore from {path}...")
    vectorstore = Chroma(persist_directory=path, embedding_function=embeddings)
    return vectorstore