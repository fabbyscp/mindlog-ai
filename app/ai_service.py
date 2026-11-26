from google import genai
from google.genai import types

from app.config import settings

client = genai.Client(api_key=settings.gemini_api_key)

EMBEDDING_MODEL = "gemini-embedding-001"
PREFERRED_MODELS = ["gemini-3.8-flash", "gemini-4-hydrogen"]


def get_available_generation_models() -> list[str]:
    """Retorna os modelos preferidos + até 3 alternativas válidas na conta."""
    models = list(PREFERRED_MODELS)
    try:
        for m in client.models.list():
            name = m.name.replace("models/", "")
            supported = getattr(m, "supported_actions", None) or getattr(
                m, "supported_generation_methods", []
            )
            if (
                "generateContent" in supported
                and "embedding" not in name
                and "vision" not in name
                and "tts" not in name
                and name not in models
            ):
                models.append(name)
            if len(models) >= 5:
                break
    except Exception:
        pass
    return models


def generate_embedding(text: str, task_type: str = "RETRIEVAL_DOCUMENT") -> list[float]:
    response = client.models.embed_content(
        model=EMBEDDING_MODEL,
        contents=text,
        config=types.EmbedContentConfig(
            task_type=task_type,
            output_dimensionality=768,
        ),
    )
    return response.embeddings[0].values


def generate_rag_answer(question: str, context_entries: list[str]) -> str:
    if not context_entries:
        return "Ainda não encontrei registros no seu diário relacionados a essa pergunta."

    context_block = "\n\n".join(
        f"- Registro {i + 1}: {entry}" for i, entry in enumerate(context_entries)
    )

    prompt = f"""Você é um assistente reflexivo e acolhedor que ajuda o usuário a identificar padrões emocionais e gatilhos no próprio diário.
Responda à pergunta usando EXCLUSIVAMENTE os registros fornecidos abaixo.
Se os registros não tiverem informação suficiente para responder, diga isso claramente sem inventar nada.

Registros recuperados do diário:
{context_block}

Pergunta do usuário: {question}
"""

    last_error = None
    for model_name in get_available_generation_models():
        try:
            response = client.models.generate_content(
                model=model_name,
                contents=prompt,
            )
            return response.text
        except Exception as exc:
            last_error = exc
            continue

    raise RuntimeError(f"Todos os modelos de geração falharam: {last_error}")