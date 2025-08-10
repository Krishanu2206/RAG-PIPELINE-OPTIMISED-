from pydantic import BaseModel, HttpUrl
from typing import List

class RunRequest(BaseModel):
    documents: str
    questions: List[str]

class RunResponse(BaseModel):
    answers: List[str]

class KnownQAPair(BaseModel):
    question: str
    answer: str

class StoreKnownRequest(BaseModel):
    documents: str
    pairs: List[KnownQAPair]

class StoreKnownResponse(BaseModel):
    stored: int
