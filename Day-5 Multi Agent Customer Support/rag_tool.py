import os
from pathlib import Path
from dotenv import load_dotenv
from crewai.tools import tool
from langchain_community.document_loaders import PyPDFLoader
from langchain_community.vectorstores import FAISS
from langchain_openai import OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

load_dotenv()

PDF_PATH = "LIC_Money_Back_Plan.pdf"
INDEX_DIR = "faiss_lic_money_back_index"


def get_or_build_vectorstore() -> FAISS:
    """Load a persisted FAISS index or build it from LIC_Money_Back_Plan.pdf."""
    embeddings = OpenAIEmbeddings(model="text-embedding-3-small")

    index_path = Path(INDEX_DIR)
    if index_path.exists():
        return FAISS.load_local(
            INDEX_DIR,
            embeddings,
            allow_dangerous_deserialization=True,
        )

    if not Path(PDF_PATH).exists():
        raise FileNotFoundError(f"PDF not found at: {PDF_PATH}")

    loader = PyPDFLoader(PDF_PATH)
    pages = loader.load()

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks = splitter.split_documents(pages)

    vectorstore = FAISS.from_documents(chunks, embeddings)
    vectorstore.save_local(INDEX_DIR)
    return vectorstore


# Initialize once so repeated tool calls don't reload the index from disk
VECTORSTORE = get_or_build_vectorstore()

MAX_L2_DISTANCE = 1.15  # Tune based on your smoke tests with LIC_Money_Back_Plan.pdf
ALLOWED_PLAN_KEYWORDS = ("money back", "money-back", "moneyback")

@tool("search_lic_plan_kb")
def search_lic_plan_kb(query: str) -> str:
    """Search the LIC Money Back Plan PDF knowledge base using FAISS semantic retrieval.
    Only answers queries explicitly about the Money Back Plan; otherwise returns 'NO_RELEVANT_INFO'.
    """
    query_lower = query.lower()
    if not any(kw in query_lower for kw in ALLOWED_PLAN_KEYWORDS):
        return "NO_RELEVANT_INFO"

    results = VECTORSTORE.similarity_search_with_score(query, k=4)
    if not results:
        return "NO_RELEVANT_INFO"

    formatted_chunks = []
    for doc, score in results:
        if score > MAX_L2_DISTANCE:
            continue
        page = doc.metadata.get("page", "unknown")
        content = doc.page_content.strip().replace("\n", " ")
        formatted_chunks.append(f"[Page {page} | L2 distance: {score:.3f}] {content}")

    if not formatted_chunks:
        return "NO_RELEVANT_INFO"

    return "\n\n".join(formatted_chunks)