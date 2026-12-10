"""HTTP and WebSocket API of the interactive simulator."""
import json
import math
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from simulator.server import _clean, create_app


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setenv("DRL4IM_SIM_CACHE", str(tmp_path / "cache"))
    with TestClient(create_app(upload_root=tmp_path / "uploads")) as c:
        yield c


def test_presets_and_methods(client):
    assert {p["id"] for p in client.get("/api/presets").json()} >= {"scene1", "scene2", "scene3", "e19"}
    keys = {m["key"] for m in client.get("/api/methods", params={"scenario": "cpp_A"}).json()}
    assert "run:ddqn-v2_cpp_A_s0" in keys


def test_preset_methods_and_scenarios(client):
    r = client.get("/api/preset_methods", params={"preset": "scene1", "scenario": "cpp_A"}).json()
    assert r["methods"][:2] == ["dp:finite", "rule:blind"] and r["focus"] is None
    names = {s["name"] for s in client.get("/api/scenarios").json()}
    assert {"cpp_A", "gp_K2s_cal8", "gp_K4_fr"} <= names
    assert client.get("/api/preset_methods", params={"preset": "nope", "scenario": "cpp_A"}).status_code == 400


def test_episode_and_cold_dp(client):
    r = client.post("/api/episode", json={"scenario": "cpp_A", "methods": ["rule:blind", "paper:e"], "seed": 10000})
    assert r.status_code == 200 and len(r.json()["steps"]) == 100 and "refs" in r.json()
    r = client.post("/api/episode", json={"scenario": "cpp_A", "methods": ["dp:finite"]})
    assert r.status_code == 409 and r.json()["error"] == "dp_cache_cold"
    assert client.get("/api/dp/status", params={"scenario": "cpp_A"}).json()["state"] == "cold"


def test_episode_errors(client):
    r = client.post("/api/episode", json={"scenario": "nope", "methods": ["paper:e"]})
    assert r.status_code == 400 and r.json()["error"] == "unknown_scenario"
    r = client.post("/api/episode", json={"scenario": "cpp_A", "methods": ["rule:nope"]})
    assert r.status_code == 400 and r.json()["error"] == "unknown_method"
    r = client.post("/api/episode", json={"scenario": "cpp_A", "methods": ["run:ddqn-v2_gp_K4_s0"]})
    assert r.status_code == 422 and r.json()["error"] == "incompatible"
    r = client.post("/api/episode", json={"scenario": "cpp_A", "methods": ["paper:e"] * 7})
    assert r.status_code == 400 and r.json()["error"] == "bad_request"


def test_upload_good_and_bad(client):
    d = Path("results/ddqn-v2_gp_K4_s0")
    ok = client.post("/api/upload", files={"q_pt": open(d / "q.pt", "rb"), "config_json": open(d / "config.json", "rb")})
    assert ok.status_code == 200 and ok.json()["key"].startswith("upload:")
    key = ok.json()["key"]
    assert key in {m["key"] for m in client.get("/api/methods", params={"scenario": "gp_K4"}).json()}
    r = client.post("/api/episode", json={"scenario": "gp_K4", "methods": [key, "run:ddqn-v2_gp_K4_s0"], "seed": 10000})
    a, b = r.json()["totals"]
    assert r.status_code == 200 and a["cost_rate"] == b["cost_rate"]
    bad_cfg = json.loads((d / "config.json").read_text()); bad_cfg["scenario"] = "gp_K6s"
    bad = client.post("/api/upload", files={"q_pt": open(d / "q.pt", "rb"),
                                            "config_json": ("config.json", json.dumps(bad_cfg))})
    assert bad.status_code == 422 and bad.json()["error"] == "bad_upload"
    junk = client.post("/api/upload", files={"q_pt": ("q.pt", b"x"), "config_json": ("config.json", b"{")})
    assert junk.status_code == 422 and junk.json()["error"] == "bad_upload"


def test_batch_cancel_then_rerun(client):
    with client.websocket_connect("/api/batch") as ws:
        ws.send_json({"scenario": "cpp_A", "methods": ["rule:blind", "paper:e"], "n": 400})
        assert ws.receive_json()["type"] == "start"
        ws.send_json({"type": "cancel"})
        while (m := ws.receive_json())["type"] not in ("cancelled", "done"):
            pass
    with client.websocket_connect("/api/batch") as ws:
        ws.send_json({"scenario": "cpp_A", "methods": ["rule:blind"], "n": 25})
        while (m := ws.receive_json())["type"] != "done":
            pass
        assert m["stats"]["rule:blind"]["n"] == 25 and "refs" in m


def test_batch_rejects_cold_dp_and_unknown(client):
    with client.websocket_connect("/api/batch") as ws:
        ws.send_json({"scenario": "cpp_A", "methods": ["dp:finite"], "n": 25})
        m = ws.receive_json()
        assert m["type"] == "error" and m["error"] == "dp_cache_cold"
    with client.websocket_connect("/api/batch") as ws:
        ws.send_json({"scenario": "cpp_A", "methods": ["rule:nope"], "n": 25})
        m = ws.receive_json()
        assert m["type"] == "error" and m["error"] == "unknown_method"


def test_pareto_info_and_index(client):
    p = client.get("/api/pareto/gp_K4_fr").json()
    assert len(p["rules"]) == 48 and len(p["agents"]) == 5
    assert client.get("/api/pareto/cpp_A").json()["agents"] == []
    assert {r["scenario"] for r in client.get("/api/info/acquisition").json()} >= {"cpp_A", "gp_K6s"}
    assert client.get("/api/dp/status", params={"scenario": "gp_K4"}).status_code == 400


def test_clean_replaces_non_finite():
    assert _clean({"a": [1.0, float("nan")], "b": float("inf"), "c": (2, "x")}) == {"a": [1.0, None], "b": None, "c": [2, "x"]}
    assert not any(isinstance(v, float) and math.isnan(v) for v in _clean([float("nan")]) if v is not None)


def test_the_real_server_can_accept_websockets():
    """Batch mode talks over a WebSocket. TestClient needs no WebSocket library, uvicorn does."""
    import uvicorn
    cfg = uvicorn.Config(create_app(), ws="auto")
    cfg.load()
    assert cfg.ws_protocol_class is not None
