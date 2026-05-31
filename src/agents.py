from langchain_ollama import OllamaLLM
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough
from langgraph.graph import StateGraph, END
from typing import TypedDict
import os
from dotenv import load_dotenv
from src.helper import download_hugging_face_embeddings

load_dotenv()

# ---------- State ----------
class AgentState(TypedDict):
    query: str
    specialty: str
    context: str
    answer: str

# ---------- Load shared resources ----------
embeddings = download_hugging_face_embeddings()
vectorstore = FAISS.load_local(
    "faiss_index",
    embeddings,
    allow_dangerous_deserialization=True
)
retriever = vectorstore.as_retriever(search_kwargs={"k": 5})

llm = OllamaLLM(
    model=os.getenv("MODEL_NAME", "llama3.2"),
    base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"),
    temperature=0.4,
)

# ---------- Triage Agent ----------
def triage_agent(state: AgentState) -> AgentState:
    """Routes the query to the correct specialist."""
    triage_prompt = ChatPromptTemplate.from_messages([
        ("system", """You are a medical triage assistant.
         Read the query and respond with ONLY one word — the specialty:
         - neurology (brain, nerves, headache, seizure, stroke, memory)
         - cardiology (heart, chest pain, blood pressure, cholesterol)
         - endocrinology (diabetes, thyroid, hormones, insulin, obesity)
         - general (anything else)
         Respond with only the one word, nothing else."""),
        ("human", "{query}")
    ])
    chain = triage_prompt | llm | StrOutputParser()
    specialty = chain.invoke({"query": state["query"]}).strip().lower()

    # Normalize response
    if specialty not in ["neurology", "cardiology", "endocrinology"]:
        specialty = "general"

    print(f"[triage] Routed to: {specialty}")
    return {**state, "specialty": specialty}

# ---------- Helper: build specialist chain ----------
def build_specialist_chain(specialty_context: str):
    prompt = ChatPromptTemplate.from_messages([
        ("system", f"""You are an expert {specialty_context} specialist.
         Use ONLY the context below to answer the question.
         If the answer is not in the context say:
         'I don't have enough information in my medical database to answer that.'
         Keep your answer clear and concise (2-4 sentences).
         Always recommend consulting a qualified doctor for personal medical decisions.

         Context: {{context}}"""),
        ("human", "{query}")
    ])

    def format_docs(docs):
        return "\n\n".join(doc.page_content for doc in docs)

    chain = (
        {"context": retriever | format_docs, "query": RunnablePassthrough()}
        | prompt
        | llm
        | StrOutputParser()
    )
    return chain

# ---------- Specialist Agents ----------
def neurology_agent(state: AgentState) -> AgentState:
    print("[agent] Neurology specialist responding...")
    chain = build_specialist_chain("neurology")
    answer = chain.invoke(state["query"])
    return {**state, "answer": f"[Neurology Specialist]\n{answer}"}

def cardiology_agent(state: AgentState) -> AgentState:
    print("[agent] Cardiology specialist responding...")
    chain = build_specialist_chain("cardiology")
    answer = chain.invoke(state["query"])
    return {**state, "answer": f"[Cardiology Specialist]\n{answer}"}

def endocrinology_agent(state: AgentState) -> AgentState:
    print("[agent] Endocrinology specialist responding...")
    chain = build_specialist_chain("endocrinology")
    answer = chain.invoke(state["query"])
    return {**state, "answer": f"[Endocrinology Specialist]\n{answer}"}

def general_agent(state: AgentState) -> AgentState:
    print("[agent] General medicine specialist responding...")
    chain = build_specialist_chain("general medicine")
    answer = chain.invoke(state["query"])
    return {**state, "answer": f"[General Medicine Specialist]\n{answer}"}

# ---------- Router function ----------
def route_to_specialist(state: AgentState) -> str:
    return state["specialty"]

# ---------- Build LangGraph ----------
def build_medical_graph():
    graph = StateGraph(AgentState)

    # Add nodes
    graph.add_node("triage", triage_agent)
    graph.add_node("neurology", neurology_agent)
    graph.add_node("cardiology", cardiology_agent)
    graph.add_node("endocrinology", endocrinology_agent)
    graph.add_node("general", general_agent)

    # Entry point
    graph.set_entry_point("triage")

    # Conditional routing from triage
    graph.add_conditional_edges(
        "triage",
        route_to_specialist,
        {
            "neurology": "neurology",
            "cardiology": "cardiology",
            "endocrinology": "endocrinology",
            "general": "general"
        }
    )

    # All specialists end after responding
    graph.add_edge("neurology", END)
    graph.add_edge("cardiology", END)
    graph.add_edge("endocrinology", END)
    graph.add_edge("general", END)

    return graph.compile()

# Build the graph once at import time
medical_graph = build_medical_graph()

def run_medical_agent(query: str) -> str:
    """Main entry point — runs the full multi-agent pipeline."""
    result = medical_graph.invoke({
        "query": query,
        "specialty": "",
        "context": "",
        "answer": ""
    })
    return result["answer"]
