from langchain_community.document_loaders import PyMuPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
import os


def load_pdf(data_path):
    """Load all PDFs from a directory, return list of Document objects."""
    documents = []
    for filename in os.listdir(data_path):
        if filename.endswith(".pdf"):
            loader = PyMuPDFLoader(os.path.join(data_path, filename))
            documents.extend(loader.load())
    print(f"[helper] Loaded {len(documents)} pages from PDFs in '{data_path}'")
    return documents


def text_split(extracted_data):
    """Split documents into chunks of 500 tokens with 20 overlap."""
    splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=20)
    chunks = splitter.split_documents(extracted_data)
    print(f"[helper] Created {len(chunks)} text chunks")
    return chunks


def download_hugging_face_embeddings():
    """Load sentence-transformers embedding model (free, local)."""
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )
    print("[helper] Embedding model loaded: all-MiniLM-L6-v2")
    return embeddings
