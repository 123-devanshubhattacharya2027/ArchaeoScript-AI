"""Streamlit interface for ArchaeoScript AI image analysis."""

from __future__ import annotations

import hashlib
import sys
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import requests
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.preprocessing.enhance_edges import process_image_stages
from src.preprocessing.preprocess import apply_clahe_gray


ALLOWED_IMAGE_TYPES = ["jpg", "jpeg", "png", "webp", "bmp"]
ENGINE_OPTIONS = {
    "Engine A: Indus Pattern Recognition / Embedding & Matching": "indus",
    "Engine B: Brahmi OCR & Transliteration": "brahmi",
}


def decode_and_preprocess(image_bytes: bytes) -> dict[str, np.ndarray]:
    """Decode uploaded image bytes and build the live OpenCV preview stages."""
    encoded_image = np.frombuffer(image_bytes, dtype=np.uint8)
    image_bgr = cv2.imdecode(encoded_image, cv2.IMREAD_COLOR)
    if image_bgr is None:
        raise ValueError("This file could not be decoded as an image.")

    clahe_gray = apply_clahe_gray(image_bgr)
    _, binary, edges = process_image_stages(clahe_gray)
    return {
        "clahe": cv2.cvtColor(clahe_gray, cv2.COLOR_GRAY2RGB),
        "binary": cv2.cvtColor(binary, cv2.COLOR_GRAY2RGB),
        "edges": cv2.cvtColor(edges, cv2.COLOR_GRAY2RGB),
    }


def request_backend_health(api_url: str) -> tuple[bool, dict[str, Any] | None, str | None]:
    """Query the FastAPI health endpoint and return display-friendly status."""
    try:
        response = requests.get(f"{api_url}/health", timeout=5)
        response.raise_for_status()
        health = response.json()
    except ValueError as error:
        return False, None, f"Backend returned invalid JSON: {error}"
    except requests.RequestException as error:
        return False, None, str(error)

    if not isinstance(health, dict) or health.get("status") != "ok":
        return False, None, "Backend returned an unexpected health response."
    return True, health, None


def request_analysis(
    api_url: str,
    script_type: str,
    filename: str,
    image_bytes: bytes,
    content_type: str | None,
) -> dict[str, Any]:
    """Submit an image and script selection to the FastAPI analysis endpoint."""
    response = requests.post(
        f"{api_url}/api/v1/analyze",
        files={
            "file": (
                filename,
                image_bytes,
                content_type or "application/octet-stream",
            )
        },
        data={"script_type": script_type},
        timeout=60,
    )

    if not response.ok:
        try:
            error_detail = response.json().get("detail", response.text)
        except (ValueError, AttributeError):
            error_detail = response.text
        raise RuntimeError(f"Backend returned HTTP {response.status_code}: {error_detail}")

    try:
        result = response.json()
    except ValueError as error:
        raise ValueError(f"Backend returned invalid JSON: {error}") from error
    if not isinstance(result, dict):
        raise ValueError("Backend returned an unexpected analysis response.")
    return result


def render_analysis_result(result: dict[str, Any]) -> None:
    """Render response metadata, detections, and the raw payload."""
    st.subheader("Analysis results")
    if result.get("is_mock"):
        st.info("Placeholder response: real YOLO, FAISS, and OCR inference is not connected yet.")

    metadata = [
        ("Status", result.get("status", "Unavailable")),
        ("Script engine", result.get("script_type", "Unavailable")),
        ("Filename", result.get("filename", "Unavailable")),
        ("Processed preview", result.get("processed_preview_path", "Unavailable")),
    ]
    columns = st.columns(len(metadata))
    for column, (label, value) in zip(columns, metadata):
        column.caption(label)
        column.write(value)

    detections = result.get("detections", [])
    if isinstance(detections, list) and detections:
        rows = []
        for detection in detections:
            if not isinstance(detection, dict):
                continue
            bbox = detection.get("bbox")
            rows.append(
                {
                    "Label / OCR": detection.get("label", ""),
                    "Confidence": detection.get("confidence"),
                    "Bounding box (normalized xyxy)": (
                        ", ".join(f"{coordinate:.3f}" for coordinate in bbox)
                        if isinstance(bbox, (list, tuple))
                        else "Not provided"
                    ),
                    "Similarity": detection.get("similarity_score", "Not provided"),
                }
            )
        if rows:
            st.dataframe(rows, use_container_width=True)
        else:
            st.info("The backend did not return any displayable detections.")
    else:
        st.info("No detections or OCR results were returned.")

    with st.expander("Raw JSON response"):
        st.json(result)


def main() -> None:
    """Render the frontend and coordinate local preprocessing with backend analysis."""
    st.set_page_config(
        page_title="ArchaeoScript AI",
        page_icon="A",
        layout="wide",
    )
    st.title("ArchaeoScript AI")
    st.caption("Computational Epigraphical & Pattern Analysis Platform")

    with st.sidebar:
        st.header("Analysis settings")
        selected_engine = st.selectbox("Script Engine", options=list(ENGINE_OPTIONS))
        script_type = ENGINE_OPTIONS[selected_engine]
        api_url_input = st.text_input(
            "Backend API URL",
            value="http://127.0.0.1:8000",
            help="Base URL of the local FastAPI service.",
        )
        api_url = api_url_input.strip().rstrip("/")

        if st.button("Check backend health", use_container_width=True):
            if not api_url:
                st.session_state["backend_health"] = {
                    "url": api_url,
                    "ok": False,
                    "health": None,
                    "error": "Enter a backend URL first.",
                }
            else:
                is_healthy, health, error = request_backend_health(api_url)
                st.session_state["backend_health"] = {
                    "url": api_url,
                    "ok": is_healthy,
                    "health": health,
                    "error": error,
                }

        health_state = st.session_state.get("backend_health")
        if not health_state:
            st.caption("Backend status: not checked")
        elif health_state["url"] != api_url:
            st.caption("Backend URL changed; check its health again.")
        elif health_state["ok"]:
            version = health_state["health"].get("version", "unknown")
            st.success(f"Backend online (v{version})")
        else:
            st.error(f"Backend unavailable: {health_state['error']}")

    st.header("Inscription workspace")
    uploaded_file = st.file_uploader(
        "Upload an inscription image",
        type=ALLOWED_IMAGE_TYPES,
        help="Supported formats: JPG, JPEG, PNG, WEBP, BMP.",
    )

    if uploaded_file is None:
        st.info("Upload an inscription image to inspect its preprocessing stages and analyze it.")

    preview_stages: dict[str, np.ndarray] | None = None
    upload_bytes: bytes | None = None
    upload_fingerprint: tuple[str, str, str] | None = None
    if uploaded_file is not None:
        upload_bytes = uploaded_file.getvalue()
        st.caption(f"Selected image: {uploaded_file.name}")
        try:
            preview_stages = decode_and_preprocess(upload_bytes)
        except (ValueError, cv2.error) as error:
            st.error(f"Could not prepare image previews: {error}")
        else:
            tabs = st.tabs(
                ["Original", "CLAHE", "Adaptive Binarization", "Canny Edges"]
            )
            with tabs[0]:
                st.image(upload_bytes, caption="Original upload", use_container_width=True)
            with tabs[1]:
                st.image(preview_stages["clahe"], caption="CLAHE grayscale", use_container_width=True)
            with tabs[2]:
                st.image(
                    preview_stages["binary"],
                    caption="Adaptive threshold preview",
                    use_container_width=True,
                )
            with tabs[3]:
                st.image(preview_stages["edges"], caption="Canny edges", use_container_width=True)

            upload_fingerprint = (
                uploaded_file.name,
                hashlib.sha256(upload_bytes).hexdigest(),
                script_type,
            )

    analyze_clicked = st.button(
        "Analyze Inscription",
        type="primary",
        disabled=uploaded_file is None or upload_bytes is None or preview_stages is None,
    )
    if analyze_clicked and uploaded_file is not None and upload_bytes is not None:
        if not api_url:
            st.error("Enter a backend API URL before submitting the image.")
        else:
            with st.spinner("Sending image to the analysis backend..."):
                try:
                    result = request_analysis(
                        api_url,
                        script_type,
                        uploaded_file.name,
                        upload_bytes,
                        uploaded_file.type,
                    )
                except requests.RequestException as error:
                    st.error(f"Could not reach the backend: {error}")
                except (RuntimeError, ValueError) as error:
                    st.error(str(error))
                else:
                    st.session_state["analysis_result"] = {
                        "fingerprint": upload_fingerprint,
                        "api_url": api_url,
                        "result": result,
                    }

    saved_analysis = st.session_state.get("analysis_result")
    if (
        saved_analysis
        and upload_fingerprint is not None
        and saved_analysis["fingerprint"] == upload_fingerprint
        and saved_analysis["api_url"] == api_url
    ):
        render_analysis_result(saved_analysis["result"])


if __name__ == "__main__":
    main()
