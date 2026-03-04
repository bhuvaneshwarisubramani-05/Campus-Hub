from fastapi import FastAPI
from pydantic import BaseModel
from app.rag import ask_question

app = FastAPI(title="Campus Hub - University Knowledge Assistant")

class QuestionRequest(BaseModel):
    question: str

@app.post("/ask")
def ask(request: QuestionRequest):
    return ask_question(request.question)