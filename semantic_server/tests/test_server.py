from fastapi.testclient import TestClient

from server import app

client = TestClient(app)


def test_health_returns_ok():
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json() == {"status": "ok"}


def test_sample_identity_returns_253_floats():
    resp = client.post(
        "/sample_identity", json={"gender": 0, "ethnicity": 1, "seed": 7}
    )
    assert resp.status_code == 200
    identity = resp.json()["identity"]
    assert len(identity) == 253
    assert all(isinstance(v, float) for v in identity)


def test_sample_identity_same_seed_is_deterministic():
    a = client.post(
        "/sample_identity", json={"gender": 0, "ethnicity": 1, "seed": 7}
    ).json()["identity"]
    b = client.post(
        "/sample_identity", json={"gender": 0, "ethnicity": 1, "seed": 7}
    ).json()["identity"]
    assert a == b


def test_sample_identity_different_seed_differs():
    a = client.post(
        "/sample_identity", json={"gender": 0, "ethnicity": 1, "seed": 7}
    ).json()["identity"]
    b = client.post(
        "/sample_identity", json={"gender": 0, "ethnicity": 1, "seed": 8}
    ).json()["identity"]
    assert a != b


def test_sample_identity_rejects_out_of_range_gender():
    resp = client.post(
        "/sample_identity", json={"gender": 99, "ethnicity": 1, "seed": 7}
    )
    assert resp.status_code == 400


def test_sample_identity_rejects_out_of_range_ethnicity():
    resp = client.post(
        "/sample_identity", json={"gender": 0, "ethnicity": 99, "seed": 7}
    )
    assert resp.status_code == 400


def test_sample_expression_returns_383_floats():
    resp = client.post("/sample_expression", json={"label": 5, "seed": 3})
    assert resp.status_code == 200
    expression = resp.json()["expression"]
    assert len(expression) == 383
    assert all(isinstance(v, float) for v in expression)


def test_sample_expression_same_seed_is_deterministic():
    a = client.post("/sample_expression", json={"label": 5, "seed": 3}).json()[
        "expression"
    ]
    b = client.post("/sample_expression", json={"label": 5, "seed": 3}).json()[
        "expression"
    ]
    assert a == b


def test_sample_expression_rejects_out_of_range_label():
    resp = client.post("/sample_expression", json={"label": 99, "seed": 3})
    assert resp.status_code == 400


def test_sample_identity_rejects_negative_seed():
    resp = client.post(
        "/sample_identity", json={"gender": 0, "ethnicity": 1, "seed": -1}
    )
    assert resp.status_code == 400


def test_sample_expression_rejects_negative_seed():
    resp = client.post("/sample_expression", json={"label": 5, "seed": -1})
    assert resp.status_code == 400
