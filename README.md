# MindLog AI

Aplicação de diário emocional inteligente com busca semântica e geração fundamentada (**RAG — Retrieval-Augmented Generation**), construída com **FastAPI**, **PostgreSQL (`pgvector`)** e **Google GenAI SDK**.

## Arquitetura e Decisões Técnicas

- **Embeddings Vetoriais (`gemini-embedding-001`):** Converte cada relato (`RETRIEVAL_DOCUMENT`) e cada pergunta (`RETRIEVAL_QUERY`) em vetores de 768 dimensões.
- **Busca por Similaridade (`pgvector`):** Armazena os embeddings no PostgreSQL e recupera os registros mais relevantes via distância de cosseno (`<=>`).
- **Geração Fundamentada (Anti-alucinação):** O prompt instrui o modelo a responder utilizando exclusivamente os registros recuperados do diário, declarando explicitamente quando não há contexto suficiente.
- **Fallback Dinâmico de Modelos:** Consulta os modelos disponíveis na conta via `client.models.list()` para contornar picos de indisponibilidade (`503`) sem interromper o serviço.
- **Interface Web Integrada:** Frontend leve em HTML/CSS/JS servido diretamente pelo FastAPI (`GET /`).

## Tecnologias Utilizadas

- Python 3.12+ & FastAPI
- PostgreSQL 16 + extensão `pgvector` (Docker)
- SQLAlchemy 2.0 & Pydantic v2
- Google GenAI SDK (`google-genai`)
- Pytest (testes automatizados com mocks)

## Como Executar Localmente

### 1. Clonar o repositório e criar o ambiente virtual
```bash
git clone [https://github.com/fabbyscp/mindlog-ai.git](https://github.com/fabbyscp/mindlog-ai.git)
cd mindlog-ai
python -m venv venv
# Windows:
.\venv\Scripts\activate
# Linux/Mac:
source venv/bin/activate

pip install -r requirements.txt