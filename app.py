import streamlit as st
import os

from backend.loader import load_pdfs_from_folder, split_documents
from backend.vector_store import build_vector_store, save_vector_store, load_vector_store
from backend.rag_chain import get_rag_chain
from config.settings import UPLOAD_DIR

st.set_page_config(page_title="Case 6: PDF Q&A", layout="wide")

def main():
    st.title("Semantic PDF Search (Gemini + FAISS + HF Embeddings)")

    uploaded_files = st.file_uploader("Upload PDF files", type=["pdf"], accept_multiple_files=True)

    if uploaded_files:
        if not os.path.exists(UPLOAD_DIR):
            os.makedirs(UPLOAD_DIR)

        
        for file in uploaded_files:
            with open(os.path.join(UPLOAD_DIR, file.name), "wb") as f:
                f.write(file.getbuffer())

        st.success("PDFs uploaded!")

       
        st.info("Reading PDFs...")
        docs = load_pdfs_from_folder(UPLOAD_DIR)

        st.info("Splitting text...")
        chunks = split_documents(docs)

        st.info("Creating FAISS Vector Store...")
        vector_store = build_vector_store(chunks)
        save_vector_store(vector_store)

        st.success("Processing complete! You can now ask questions.")

    
    question = st.text_input("Ask a question:")

    if st.button("Search"):
        vector_store = load_vector_store()

        if vector_store:
            retriever = vector_store.as_retriever()
            docs = retriever.get_relevant_documents(question)

            llm, prompt = get_rag_chain()

            context = "\n\n".join([doc.page_content for doc in docs])

            response = llm.invoke(
                prompt.format(question=question, context=context)
            )

            st.subheader("Answer:")
            st.write(response.content)

        else:
            st.error("No vector store found. Upload PDFs first!")

if __name__ == "__main__":
    main()
