import time
from dotenv import load_dotenv
from langchain_community.vectorstores import FAISS
from src.helper import load_pdf, text_split, download_hugging_face_embeddings

load_dotenv()

DATA_PATH = "data/"
INDEX_PATH = "faiss_index"


def build_index():
    total_start = time.time()

    # Step 1: Load PDFs
    print("\n[1/4] Loading PDFs from 'data/'...")
    t = time.time()
    documents = load_pdf(DATA_PATH)
    if not documents:
        raise ValueError(
            "No pages loaded. Make sure you have at least one PDF in the 'data/' folder."
        )
    print(f"      Done in {time.time() - t:.2f}s — {len(documents)} page(s) loaded.")

    # Step 2: Split into chunks
    print("\n[2/4] Splitting text into chunks...")
    t = time.time()
    chunks = text_split(documents)
    print(f"      Done in {time.time() - t:.2f}s — {len(chunks)} chunk(s) created.")

    # Step 3: Load embedding model
    print("\n[3/4] Loading HuggingFace embedding model...")
    t = time.time()
    embeddings = download_hugging_face_embeddings()
    print(f"      Done in {time.time() - t:.2f}s.")

    # Step 4: Build and save FAISS index
    print(f"\n[4/4] Building FAISS vector store and saving to '{INDEX_PATH}/'...")
    t = time.time()
    vectorstore = FAISS.from_documents(chunks, embeddings)
    vectorstore.save_local(INDEX_PATH)
    print(f"      Done in {time.time() - t:.2f}s.")

    print(f"\n✓ Index built successfully in {time.time() - total_start:.2f}s total.")
    print(f"  Run 'python app.py' to start the chatbot.\n")


if __name__ == "__main__":
    try:
        build_index()
    except ValueError as e:
        print(f"\n[ERROR] {e}\n")
    except Exception as e:
        print(f"\n[ERROR] Unexpected failure: {e}")
        print("Troubleshooting tips:")
        print("  • Check that your PDFs are not password-protected.")
        print("  • Ensure all dependencies are installed: pip install -r requirements.txt")
        print("  • Confirm you have an internet connection for the first embedding download.\n")
        raise
