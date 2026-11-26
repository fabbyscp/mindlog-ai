from datetime import datetime
from pydantic import BaseModel, ConfigDict, Field


class EntryCreate(BaseModel):
    content: str = Field(..., min_length=5, description="Relato ou anotação do dia")
    mood: str | None = Field(None, max_length=50, description="Humor opcional (ex: ansiosa, calma, motivada)")


class EntryResponse(BaseModel):
    id: int
    content: str
    mood: str | None
    created_at: datetime

    model_config = ConfigDict(from_attributes=True)


class AskRequest(BaseModel):
    question: str = Field(..., min_length=3, description="Pergunta sobre padrões ou registros do diário")
    limit: int = Field(3, ge=1, le=10, description="Quantidade máxima de registros recuperados")


class AskResponse(BaseModel):
    question: str
    answer: str
    sources: list[EntryResponse]