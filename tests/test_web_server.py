"""
Unit tests verifying FastAPI endpoints, telemetry API, and HTML delivery.
"""

from __future__ import annotations

import os
import unittest
from unittest.mock import patch
from fastapi.testclient import TestClient

from src.web import web_server
from src.web.web_pipeline import WebVideoPipeline


class TestWebServer(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        # Initialize pipeline in dummy/synthetic mode
        cls.pipeline = WebVideoPipeline(
            source="__dummy__",
            enable_alerts=False,
            enable_3d=False,
            enable_activity=False,
        )
        web_server.pipeline = cls.pipeline
        cls.client = TestClient(web_server.app)

    @classmethod
    def tearDownClass(cls):
        if cls.pipeline:
            cls.pipeline.stop()

    def test_index_page_returns_hero_html(self):
        """Verify that GET / immediately returns the marketing hero page (Home Portal)."""
        response = self.client.get("/")
        self.assertEqual(response.status_code, 200)
        self.assertIn("Detect falls in seconds", response.text)
        self.assertIn("Interactive 3D Skeleton Viewport", response.text)

    def test_home_page_returns_hero_html(self):
        """Verify that GET /home returns the marketing hero page."""
        response = self.client.get("/home")
        self.assertEqual(response.status_code, 200)
        self.assertIn("Detect falls in seconds", response.text)
        self.assertIn("Interactive 3D Skeleton Viewport", response.text)

    def test_dashboard_route(self):
        """Verify that GET /dashboard returns the interactive monitoring dashboard."""
        response = self.client.get("/dashboard")
        self.assertEqual(response.status_code, 200)
        self.assertIn("AI FALL DETECTION & BIOMECHANICAL MONITOR", response.text)
        self.assertIn("/video_feed", response.text)

    def test_monitor_route(self):
        """Verify that GET /monitor alias returns the monitoring dashboard."""
        response = self.client.get("/monitor")
        self.assertEqual(response.status_code, 200)
        self.assertIn("AI FALL DETECTION & BIOMECHANICAL MONITOR", response.text)

    def test_config_js_endpoint(self):
        """Verify that GET /config.js returns the branding configuration file."""
        response = self.client.get("/config.js")
        self.assertEqual(response.status_code, 200)
        self.assertIn("APP_CONFIG", response.text)

    def test_telemetry_endpoint(self):
        """Verify that GET /api/telemetry returns valid JSON metrics including 3D landmarks."""
        response = self.client.get("/api/telemetry")
        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertIn("active_persons", data)
        self.assertIn("fall_active", data)
        self.assertIn("fps", data)
        self.assertIn("focus_world_landmarks", data)
        self.assertIn("persons", data)

    def test_websocket_telemetry(self):
        """Verify that /ws/telemetry streams real-time JSON updates for Three.js."""
        with self.client.websocket_connect("/ws/telemetry") as ws:
            data = ws.receive_json()
            self.assertIn("active_persons", data)
            self.assertIn("fall_active", data)
            self.assertIn("focus_world_landmarks", data)

    def test_focus_endpoint(self):
        """Verify that POST /api/focus successfully sets focus person ID."""
        response = self.client.post("/api/focus", json={"person_id": 2})
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["focus_person_id"], 2)

        # Test reset to auto
        response_auto = self.client.post("/api/focus", json={"person_id": None})
        self.assertEqual(response_auto.status_code, 200)
        self.assertIsNone(response_auto.json()["focus_person_id"])

    def test_incidents_endpoint(self):
        """Verify that GET /api/incidents returns a list."""
        response = self.client.get("/api/incidents")
        self.assertEqual(response.status_code, 200)
        self.assertIsInstance(response.json(), list)

    def test_sources_listing_endpoint(self):
        """Verify that GET /api/sources lists available demo clips."""
        response = self.client.get("/api/sources")
        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertIn("demo_videos", data)
        self.assertIsInstance(data["demo_videos"], list)

    def test_source_endpoint_rejects_traversal_and_invalid_inputs(self):
        """Verify POST /api/source rejects path traversal, arbitrary files, and invalid indices."""
        bad_sources = [
            "",
            "   ",
            "../../etc/passwd",
            "../README.md",
            "C:/Windows/System32/drivers/etc/hosts",
            "rtsp://192.168.1.50/stream",
            "999",
            "Demo Videos/does_not_exist.mp4",
        ]
        for bad in bad_sources:
            with self.subTest(source=bad):
                resp = self.client.post("/api/source", json={"source": bad})
                self.assertEqual(resp.status_code, 400)

    def test_source_endpoint_accepts_valid_webcam_and_demo_clip(self):
        """Verify POST /api/source accepts valid webcam indices (0-15) and Demo Videos clips."""
        with patch.object(self.pipeline, "switch_source", return_value=True) as mock_switch:
            resp_cam = self.client.post("/api/source", json={"source": "0"})
            self.assertEqual(resp_cam.status_code, 200)
            self.assertEqual(resp_cam.json()["status"], "ok")
            mock_switch.assert_called_with(0)

            demo_resp = self.client.get("/api/sources").json()["demo_videos"]
            if demo_resp:
                resp_demo = self.client.post("/api/source", json={"source": demo_resp[0]})
                self.assertEqual(resp_demo.status_code, 200)
                self.assertEqual(resp_demo.json()["status"], "ok")
                self.assertEqual(mock_switch.call_count, 2)

    def test_cors_does_not_allow_arbitrary_origin_by_default(self):
        """Verify CORS only allows explicitly configured origins (never wildcard '*')."""
        resp_ok = self.client.get(
            "/api/telemetry",
            headers={"Origin": "http://localhost:8000"},
        )
        self.assertEqual(resp_ok.headers.get("access-control-allow-origin"), "http://localhost:8000")

        resp_evil = self.client.get(
            "/api/telemetry",
            headers={"Origin": "https://evil-attacker.example"},
        )
        self.assertIsNone(resp_evil.headers.get("access-control-allow-origin"))

    def test_get_allowed_origins_filters_wildcard(self):
        """Verify ALLOWED_ORIGINS strips '*' and parses comma-separated origins."""
        with patch.dict(os.environ, {"ALLOWED_ORIGINS": "*, https://app.example.com, http://localhost:3000"}):
            origins = web_server.get_allowed_origins()
            self.assertEqual(origins, ["https://app.example.com", "http://localhost:3000"])


if __name__ == "__main__":
    unittest.main()
