from fastapi.testclient import TestClient

from vision.api.server import app


def test_health_endpoint_ok():
    client = TestClient(app)
    resp = client.get("/healthz")
    assert resp.status_code == 200
    assert resp.json() == {"ok": True}
