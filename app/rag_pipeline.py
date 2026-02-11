from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_core.prompts import PromptTemplate

from config import VECTOR_DB_PATH, PROMPT_PATH, TOP_K


SIMILARITY_THRESHOLD = 0.6   # 🔑 important for hallucination control


def load_prompt():
    with open(PROMPT_PATH, "r", encoding="utf-8") as f:
        return f.read()


def get_rag_response(query):
    # 1. Load local embeddings
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

    # 2. Load FAISS index
    vector_db = FAISS.load_local(
        VECTOR_DB_PATH,
        embeddings,
        allow_dangerous_deserialization=True
    )

    # 3. Similarity search WITH SCORES
    results = vector_db.similarity_search_with_score(query, k=TOP_K)

    if not results:
        return "Not available in the provided documents.", []

    # 4. Check top similarity score
    top_doc, top_score = results[0]

    # Lower score = more similar (FAISS distance)
    # Convert to relevance
    relevance = 1 / (1 + top_score)

    if relevance < SIMILARITY_THRESHOLD:
        return "Not available in the provided documents.", []

    # 5. Build context
    retrieved_docs = [doc for doc, _ in results]
    context = "\n\n".join(doc.page_content for doc in retrieved_docs)

    # 6. Apply prompt
    prompt = PromptTemplate(
        template=load_prompt(),
        input_variables=["context", "question"]
    )

    _ = prompt.format(context=context, question=query)

    # 7. Deterministic grounded answer
    answer = top_doc.page_content


    return answer, retrieved_docs
