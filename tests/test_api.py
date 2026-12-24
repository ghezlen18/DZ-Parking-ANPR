import pytest


def test_api_whitelist_alerts_and_dashboard(tmp_path, monkeypatch):
    pytest.importorskip("fastapi")
    pytest.importorskip("httpx")
    from fastapi.testclient import TestClient

    cfg_file = tmp_path / "config.yaml"
    cfg_file.write_text(
        "cameras:\n"
        "  - id: entry_test\n"
        "    rtsp_url: 'rtsp://127.0.0.1:554/dummy'\n"
        "    target_fps: 10\n"
        "    direction: entry\n"
        "    roi_polygon: [[10, 10], [200, 10], [200, 200], [10, 200]]\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("DZ_ANPR_CONFIG", str(cfg_file))
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{(tmp_path / 'api.db').as_posix()}")
    monkeypatch.setenv("DZ_ANPR_DISABLE_CAMERAS", "1")

    from api.app import app

    with TestClient(app) as client:
        home = client.get("/")
        assert home.status_code == 200
        assert "DZ-Parking-ANPR" in home.text

        health = client.get("/api/health")
        assert health.status_code == 200
        assert health.json()["status"] == "ok"

        created = client.post(
            "/api/whitelist",
            json={
                "plate_number": "123456 122 25",
                "owner_name": "Nadia B.",
                "vehicle_description": "Dacia Sandero",
            },
        )
        assert created.status_code == 200
        item = created.json()
        assert item["plate_number"] == "123456-122-25"

        wl = client.get("/api/whitelist")
        assert wl.status_code == 200
        assert len(wl.json()) == 1

        deleted = client.delete(f"/api/whitelist/{item['id']}")
        assert deleted.status_code == 200
        assert deleted.json()["deleted"] is True
