import cv2
import numpy as np
from app import app


def _make_blank_image_bytes(ext=".png"):
    # Create a clean white image in memory so tests don't depend on an external file
    img = np.ones((200, 400), dtype=np.uint8) * 255
    ok, buf = cv2.imencode(ext, img)
    assert ok
    return buf.tobytes()


def test_index_route():
    client = app.test_client()
    response = client.get("/")
    assert response.status_code == 200


def test_predict_without_file_returns_400():
    client = app.test_client()
    response = client.post("/predict")
    assert response.status_code == 400
    assert "error" in response.get_json()


def test_predict_blank_image_returns_400():
    client = app.test_client()
    img_bytes = _make_blank_image_bytes(".png")
    response = client.post(
        "/predict",
        data={"image": (img_bytes, "test.png")},
        content_type="multipart/form-data",
    )
    assert response.status_code == 400
    assert "No symbols detected" in response.get_json().get("error", "")