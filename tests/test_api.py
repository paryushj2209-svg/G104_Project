import json
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)

VALID_REQUEST = {
    "items_in_order": 12,
    "aisle_distance_m": 150,
    "picker_exp_months": 24,
    "shelf_height_m": 1.4,
    "shift_hour": 10,
    "order_weight_kg": 11.5,
    "zone_type": "ambient",
    "shift": "Morning",
}


def test_health_returns_ok():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_predict_returns_a_number():
    response = client.post("/predict", json=VALID_REQUEST)
    assert response.status_code == 200
    assert isinstance(response.json()["prediction"], (int, float))


def test_predict_emits_json_log_line(capsys):
    response = client.post("/predict", json=VALID_REQUEST)
    assert response.status_code == 200
    captured = capsys.readouterr().out.strip().splitlines()
    assert captured
    record = json.loads(captured[-1])
    assert record["event"] == "prediction_created"
    assert isinstance(record["prediction"], float)


def test_schema_rejects_out_of_range_values():
    too_many_items = {**VALID_REQUEST, "items_in_order": 71}
    negative_experience = {**VALID_REQUEST, "picker_exp_months": -1}
    assert client.post("/predict", json=too_many_items).status_code == 422
    assert client.post("/predict", json=negative_experience).status_code == 422


def test_schema_rejects_unlisted_fields():
    response = client.post("/predict", json={**VALID_REQUEST, "date": "2026-09-01"})
    assert response.status_code == 422
