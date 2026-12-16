import io
import sys
from contextlib import nullcontext
from types import SimpleNamespace

import numpy as np
from fastapi.testclient import TestClient
from PIL import Image

from app import segmentation
from app.main import app

client = TestClient(app)


def image_bytes(color: tuple[int, int, int] = (30, 50, 70)) -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", (16, 12), color=color).save(buffer, format="PNG")
    return buffer.getvalue()


def test_health_reports_model_configuration(monkeypatch) -> None:
    monkeypatch.delenv("SAM2_CHECKPOINT", raising=False)

    response = client.get("/health")

    assert response.status_code == 200
    assert response.json()["status"] == "ok"
    assert response.json()["model"]["checkpoint_configured"] is False

    api_response = client.get("/api/health")
    assert api_response.status_code == 200
    assert api_response.json() == response.json()


def test_list_models_includes_sam2_when_ready(monkeypatch) -> None:
    monkeypatch.setattr(
        "app.main.model_status",
        lambda: {"ready": True},
    )

    response = client.get("/v1/models")

    assert response.status_code == 200
    assert response.json() == {
        "object": "list",
        "data": [
            {"id": "sam2", "object": "model", "created": 0, "owned_by": "local"}
        ],
    }


def test_list_models_is_empty_when_sam2_is_unavailable(monkeypatch) -> None:
    monkeypatch.setattr(
        "app.main.model_status",
        lambda: {"ready": False},
    )

    response = client.get("/v1/models")

    assert response.status_code == 200
    assert response.json() == {"object": "list", "data": []}


def test_segment_requires_a_prompt() -> None:
    response = client.post(
        "/api/segment",
        files={"image": ("sample.png", image_bytes(), "image/png")},
        data={"prompt": '{"points": [], "box": null}'},
    )

    assert response.status_code == 422


def test_segment_rejects_point_outside_image_before_model_loading(monkeypatch) -> None:
    monkeypatch.delenv("SAM2_CHECKPOINT", raising=False)
    response = client.post(
        "/api/segment",
        files={"image": ("sample.png", image_bytes(), "image/png")},
        data={"prompt": '{"points": [{"x": 16, "y": 5, "label": 1}]}'},
    )

    assert response.status_code == 422
    assert "within the 16x12 image" in response.json()["detail"]


def test_segment_reports_missing_checkpoint(monkeypatch) -> None:
    monkeypatch.delenv("SAM2_CHECKPOINT", raising=False)
    response = client.post(
        "/api/segment",
        files={"image": ("sample.png", image_bytes(), "image/png")},
        data={"prompt": '{"points": [{"x": 4, "y": 5, "label": 1}]}'},
    )

    assert response.status_code == 503
    assert "SAM2 checkpoint is not configured" in response.json()["detail"]


def test_segment_passes_writable_image_array_to_predictor(monkeypatch) -> None:
    observed: dict[str, bool] = {}
    monkeypatch.setattr(segmentation, "_last_image_digest", None)

    class Predictor:
        def reset_predictor(self) -> None:
            pass

        def set_image(self, image: np.ndarray) -> None:
            observed["writable"] = image.flags.writeable

        def predict(self, **_kwargs):
            return np.zeros((1, 12, 16), dtype=np.uint8), np.array([0.5]), None

    monkeypatch.setattr(segmentation, "get_predictor", Predictor)
    monkeypatch.setitem(
        sys.modules,
        "torch",
        SimpleNamespace(
            inference_mode=nullcontext,
            backends=SimpleNamespace(mps=SimpleNamespace(is_available=lambda: False)),
        ),
    )

    response = client.post(
        "/api/segment",
        files={"image": ("sample.png", image_bytes(), "image/png")},
        data={"prompt": '{"points": [{"x": 4, "y": 5, "label": 1}]}'},
    )

    assert response.status_code == 200
    assert observed["writable"] is True


def test_segment_reuses_image_embedding_until_image_changes(monkeypatch) -> None:
    monkeypatch.setattr(segmentation, "_last_image_digest", None)
    monkeypatch.setenv("SAM2_DEVICE", "mps")
    observed = {"set_image": 0, "reset": 0, "predict": 0, "empty_cache": 0}

    class Predictor:
        def reset_predictor(self) -> None:
            observed["reset"] += 1

        def set_image(self, _image: np.ndarray) -> None:
            observed["set_image"] += 1

        def predict(self, **_kwargs):
            observed["predict"] += 1
            return np.zeros((1, 12, 16), dtype=np.uint8), np.array([0.5]), None

    def empty_cache() -> None:
        observed["empty_cache"] += 1

    predictor = Predictor()
    monkeypatch.setattr(segmentation, "get_predictor", lambda: predictor)
    monkeypatch.setitem(
        sys.modules,
        "torch",
        SimpleNamespace(
            inference_mode=nullcontext,
            backends=SimpleNamespace(mps=SimpleNamespace(is_available=lambda: True)),
            mps=SimpleNamespace(empty_cache=empty_cache),
        ),
    )
    prompt = segmentation.PromptPayload.model_validate(
        {"points": [{"x": 4, "y": 5, "label": 1}]},
    )

    segmentation.segment_image(image_bytes(), prompt)
    segmentation.segment_image(image_bytes(), prompt)
    segmentation.segment_image(image_bytes((70, 50, 30)), prompt)

    assert observed == {
        "set_image": 2,
        "reset": 1,
        "predict": 3,
        "empty_cache": 1,
    }
