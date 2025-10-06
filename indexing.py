# Data ingestion
from dotenv import load_dotenv # load environment variables
load_dotenv() # load environment variables from .env file
from langchain_community.document_loaders import PyPDFLoader # load pdf file
from pathlib import Path # pathlib is a library for handling file paths
from langchain_text_splitters import RecursiveCharacterTextSplitter # split text into chunks
from langchain_openai import OpenAIEmbeddings # embed text into vectors
from langchain_qdrant import QdrantVectorStore # store vectors in qdrant

pdf_path = Path(__file__).parent / "all.pdf" # path to pdf file

# Loading
loader = PyPDFLoader(file_path=pdf_path) # load pdf file
docs = loader.load() # load pdf file

print("Docs[0]",docs[0]) # print first document

# Chunking
text_splitter = RecursiveCharacterTextSplitter( # split text into chunks
    chunk_size = 1000,
    chunk_overlap = 200
)

split_docs = text_splitter.split_documents(documents = docs) # split text into chunks

# Vector Embeddings
embedding_model = OpenAIEmbeddings( # embed text into vectors
    model = "text-embedding-3-small"
)

# Using embedding model create embeddings of split_docs and store in db

vector_store = QdrantVectorStore.from_documents( # store vectors in qdrant
    documents = split_docs,
    url="http://localhost:6333",
    collection_name="learning_vectors",
    embedding=embedding_model
)

print("Indexing of Documents Done...")