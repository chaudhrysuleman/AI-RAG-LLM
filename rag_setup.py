import os
from dotenv import load_dotenv, find_dotenv
from langchain_openai import ChatOpenAI, OpenAIEmbeddings

load_dotenv(find_dotenv())

# Ensure API keys are set
if not os.getenv("OPENAI_API_KEY"):
    print("Warning: OPENAI_API_KEY not found in environment.")

# Paths
# Calculate paths relative to the project root or current working directory
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PDF_PATH = os.path.join(BASE_DIR, "../data/catalog.pdf")
VECTORSTORE_PATH = os.path.join(BASE_DIR, "../data/vectorstore")

# LLM & Embeddings
llm_model = "gpt-3.5-turbo"
chat_llm = ChatOpenAI(temperature=0.7, model=llm_model)
embeddings = OpenAIEmbeddings()
