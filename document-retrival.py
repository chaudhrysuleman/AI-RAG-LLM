import os
import shutil
from langchain.chains import RetrievalQA
from rag_setup import chat_llm, embeddings, PDF_PATH, VECTORSTORE_PATH
from loader import load_documents
from spliter import split_documents
from embedding import create_vectorstore, get_vectorstore

def process_llm_response(llm_response):
    print(f"\nAnswer: {llm_response['result']}")
    print("\nSources:")
    for doc in llm_response["source_documents"]:
        print(f"- {doc.metadata['source']}")

def main():
    # Check if vectorstore exists
    if os.path.exists(VECTORSTORE_PATH) and os.listdir(VECTORSTORE_PATH):
        print("Vectorstore found. Loading existing embeddings...")
        vectorstore = get_vectorstore(embeddings, VECTORSTORE_PATH)
    else:
        print("Vectorstore not found. Processing new documents...")
        if not os.path.exists(PDF_PATH):
            print(f"Error: PDF file not found at {PDF_PATH}")
            return

        documents = load_documents(PDF_PATH)
        docs = split_documents(documents)
        vectorstore = create_vectorstore(docs, embeddings, VECTORSTORE_PATH)

    # retriever
    retriever = vectorstore.as_retriever(search_type="similarity", search_kwargs={"k": 2})

    # qa chain
    qa_chain = RetrievalQA.from_chain_type(llm=chat_llm, 
                                retriever=retriever,
                                chain_type="stuff", 
                                verbose=True, 
                                return_source_documents=True)

    # query
    query = "tell me about suleman?"
    print(f"\nQuery: {query}")
    llm_response = qa_chain.invoke(query)
    process_llm_response(llm_response=llm_response)

if __name__ == "__main__":
    main()
