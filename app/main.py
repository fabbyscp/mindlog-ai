from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import Depends, FastAPI, HTTPException, Response, status
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.ai_service import generate_embedding, generate_rag_answer
from app.database import get_db, init_db
from app.models import JournalEntry
from app.schemas import AskRequest, AskResponse, EntryCreate, EntryResponse

BASE_DIR = Path(__file__).resolve().parent.parent
STATIC_DIR = BASE_DIR / "static"
STATIC_DIR.mkdir(exist_ok=True)


@asynccontextmanager
async def lifespan(app: FastAPI):
    init_db()
    yield


app = FastAPI(
    title="MindLog AI",
    description="API de diário emocional com busca semântica (RAG + pgvector)",
    version="1.0.0",
    lifespan=lifespan,
)

app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


@app.get("/", include_in_schema=False)
def serve_frontend():
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/health", tags=["Status"])
def health_check():
    return {"status": "ok"}


@app.post("/entries", response_model=EntryResponse, status_code=status.HTTP_201_CREATED, tags=["Diário"])
def create_entry(payload: EntryCreate, db: Session = Depends(get_db)):
    try:
        vector = generate_embedding(payload.content, task_type="RETRIEVAL_DOCUMENT")
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=f"Erro ao gerar embedding com Gemini: {exc}",
        ) from exc

    entry = JournalEntry(
        content=payload.content,
        mood=payload.mood,
        embedding=vector,
    )
    db.add(entry)
    db.commit()
    db.refresh(entry)
    return entry


@app.get("/entries", response_model=list[EntryResponse], tags=["Diário"])
def list_entries(db: Session = Depends(get_db)):
    stmt = select(JournalEntry).order_by(JournalEntry.created_at.desc())
    return list(db.scalars(stmt).all())


@app.delete("/entries/{entry_id}", status_code=status.HTTP_204_NO_CONTENT, tags=["Diário"])
def delete_entry(entry_id: int, db: Session = Depends(get_db)):
    entry = db.get(JournalEntry, entry_id)
    if not entry:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Registro não encontrado.",
        )
    db.delete(entry)
    db.commit()
    return Response(status_code=status.HTTP_204_NO_CONTENT)


@app.post("/entries/ask", response_model=AskResponse, tags=["RAG"])
def ask_diary(payload: AskRequest, db: Session = Depends(get_db)):
    try:
        query_vector = generate_embedding(payload.question, task_type="RETRIEVAL_QUERY")
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=f"Erro ao vetorizar pergunta: {exc}",
        ) from exc

    # Busca por similaridade de cosseno no pgvector (<=>)
    stmt = (
        select(JournalEntry)
        .order_by(JournalEntry.embedding.cosine_distance(query_vector))
        .limit(payload.limit)
    )
    related_entries = list(db.scalars(stmt).all())

    answer = generate_rag_answer(
        question=payload.question,
        context_entries=[e.content for e in related_entries],
    )

    return AskResponse(
        question=payload.question,
        answer=answer,
        sources=related_entries,
    )