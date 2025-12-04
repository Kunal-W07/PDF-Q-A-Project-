import os
from langchain_community.vectorstores import FAISS
from backend.embeddings import get_embeddings
from config.settings import FAISS_DIR

def build_vector_store(chunks):
    embedder = get_embeddings()

    texts = [doc.page_content for doc in chunks]
    metadatas = [doc.metadata for doc in chunks]

    vector_store = FAISS.from_texts(
        texts=texts,
        embedding=embedder,
        metadatas=metadatas
    )

    return vector_store


def save_vector_store(vector_store):
    if not os.path.exists(FAISS_DIR):
        os.makedirs(FAISS_DIR)

    vector_store.save_local(FAISS_DIR)


def load_vector_store():
    if os.path.exists(FAISS_DIR):
        return FAISS.load_local(FAISS_DIR, get_embeddings(), allow_dangerous_deserialization=True)

    return None
