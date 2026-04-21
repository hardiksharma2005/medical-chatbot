from flask import Flask, render_template, request
from langchain_community.vectorstores import FAISS
from langchain_ollama import OllamaLLM
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough
from src.helper import download_hugging_face_embeddings
from src.prompt import system_prompt
from dotenv import load_dotenv
import os

load_dotenv()

app = Flask(__name__)

print("[startup] Loading embeddings...")
embeddings = download_hugging_face_embeddings()

print("[startup] Loading FAISS index...")
vectorstore = FAISS.load_local(
    "faiss_index",
    embeddings,
    allow_dangerous_deserialization=True
)

retriever = vectorstore.as_retriever(search_kwargs={"k": 3})

print("[startup] Connecting to Ollama...")
llm = OllamaLLM(
    model=os.getenv("MODEL_NAME", "llama3.2"),
    base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"),
    temperature=0.4,
)

prompt = ChatPromptTemplate.from_messages([
    ("system", system_prompt),
    ("human", "{input}"),
])

def format_docs(docs):
    return "\n\n".join(doc.page_content for doc in docs)

rag_chain = (
    {
        "context": retriever | format_docs,
        "input": RunnablePassthrough()
    }
    | prompt
    | llm
    | StrOutputParser()
)

@app.route("/")
def index():
    return render_template("chat.html")

@app.route("/get", methods=["POST"])
def chat():
    user_msg = request.form.get("msg", "").strip()
    if not user_msg:
        return "Please enter a question."
    try:
        response = rag_chain.invoke(user_msg)
        return response
    except Exception as e:
        return f"Error: {str(e)}"

if __name__ == "__main__":
    print("[startup] MediBot running at http://localhost:8080")
    app.run(host="0.0.0.0", port=8080, debug=True)
