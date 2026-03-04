from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_ollama import ChatOllama
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough

CHROMA_PATH = "chroma_db"

# Embeddings
embeddings = HuggingFaceEmbeddings(
    model_name="all-MiniLM-L6-v2"
)

# Load vector DB
vectorstore = Chroma(
    persist_directory=CHROMA_PATH,
    embedding_function=embeddings
)

retriever = vectorstore.as_retriever(search_kwargs={"k": 1})

# Prompt
prompt = PromptTemplate.from_template(
"""
You are a university knowledge assistant.

Answer the question using the context below in **one short sentence**.
If the answer is not found in the context, say:
"I do not have official information about that."

Context:
{context}

Question:
{question}
"""
)

# Ollama LLM
llm = ChatOllama(
    model="phi3:mini",
    temperature=0,
    num_predict=80
)

# RAG pipeline
rag_chain = (
    {
        "context": retriever,
        "question": RunnablePassthrough(),
    }
    | prompt
    | llm
    | StrOutputParser()
)

def ask_question(question: str):
    answer = rag_chain.invoke(question)

    return {
        "answer": answer
    }