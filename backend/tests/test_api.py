import pytest
from fastapi.testclient import TestClient

from app.main import create_app


@pytest.fixture
def client(fake):
    return TestClient(create_app({"a": fake("a", text="hi"), "b": fake("b", text="yo")}))


def test_health(client):
    assert client.get("/api/health").json() == {"status": "ok", "providers": 2}


def test_providers_never_expose_keys(client):
    body = client.get("/api/providers").text
    assert "key" not in body.lower()


def test_chat_multi(client):
    r = client.post("/api/chat", json={"prompt": "hello", "mode": "multi"})
    assert r.status_code == 200
    assert {x["text"] for x in r.json()["results"]} == {"hi", "yo"}


def test_chat_single(client):
    r = client.post("/api/chat", json={"prompt": "hello"})
    assert r.json()["answer"] == "hi"


@pytest.mark.parametrize("body", [{}, {"prompt": ""}, {"prompt": "x", "temperature": 9}, {"prompt": "x", "max_tokens": 0}, {"prompt": "x", "mode": "nope"}])
def test_validation(client, body):
    assert client.post("/api/chat", json=body).status_code == 422


def test_no_providers_503(fake):
    assert TestClient(create_app({})).post("/api/chat", json={"prompt": "x"}).status_code == 503


def test_token_auth(client, monkeypatch):
    monkeypatch.setenv("APP_TOKEN", "s3cret")
    assert client.get("/api/providers").status_code == 401
    assert client.get("/api/providers", headers={"Authorization": "Bearer wrong"}).status_code == 401
    assert client.get("/api/providers", headers={"Authorization": "Bearer s3cret"}).status_code == 200
    assert client.get("/api/health").status_code == 200


def test_index_served(client):
    assert "Multi-LLM" in client.get("/").text
