from langchain_google_genai import ChatGoogleGenerativeAI
from langchain.prompts import ChatPromptTemplate
from config.settings import GOOGLE_API_KEY

def get_rag_chain():
    llm = ChatGoogleGenerativeAI(
        model="gemini-1.5-flash",
        google_api_key=GOOGLE_API_KEY,
        api_version="v1",      
        temperature=0.2
    )

    prompt = ChatPromptTemplate.from_template("""
Use the following context to answer the question accurately.

Question: {question}

Context:
{context}

Answer:
""")

    return llm, prompt
