from fastapi.testclient import TestClient
from backend.main import app
client=TestClient(app)
def test_empty_ingest_rejected():
    assert client.post('/ingest',json={'text':'  '}).status_code==400
