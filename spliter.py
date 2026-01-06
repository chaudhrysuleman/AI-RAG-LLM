from langchain.text_splitter import RecursiveCharacterTextSplitter

def split_documents(documents):
    """Split documents into smaller chunks."""
    print("Splitting documents...")
    spliter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=20)
    docs = spliter.split_documents(documents)
    return docs