from unittest.mock import patch
from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)

FAKE_VECTOR = [0.01] * 768


def test_health_check():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


@patch("app.main.generate_rag_answer", return_value="Caminhar ao ar livre ajudou a reduzir sua ansiedade.")
@patch("app.main.generate_embedding", return_value=FAKE_VECTOR)
def test_crud_and_rag_flow(mock_embed, mock_rag):
    # 1. Criar um relato
    create_res = client.post(
        "/entries",
        json={"content": "Caminhei no parque e me senti mais calma.", "mood": "calma"},
    )
    assert create_res.status_code == 201
    created = create_res.json()
    entry_id = created["id"]
    assert created["mood"] == "calma"

    # 2. Listar relatos
    list_res = client.get("/entries")
    assert list_res.status_code == 200
    assert any(item["id"] == entry_id for item in list_res.json())

    # 3. Consultar via RAG
    ask_res = client.post(
        "/entries/ask",
        json={"question": "O que me ajudou com a ansiedade?", "limit": 2},
    )
    assert ask_res.status_code == 200
    ask_data = ask_res.json()
    assert ask_data["answer"] == "Caminhar ao ar livre ajudou a reduzir sua ansiedade."
    assert len(ask_data["sources"]) >= 1

    # 4. Excluir o relato de teste (limpando o banco)
    del_res = client.delete(f"/entries/{entry_id}")
    assert del_res.status_code == 204

    # 5. Confirmar que tentar excluir novamente retorna 404
    del_again = client.delete(f"/entries/{entry_id}")
    assert del_again.status_code == 404