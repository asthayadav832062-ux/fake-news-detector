"""
image_check.py
-----------------
Image verification for the Fake News Detector, mirroring the same
philosophy as verify.py for text: combine a pattern-based model with
live, real-world cross-checking rather than trusting one signal alone.

Two independent checks:

1. AI-GENERATED DETECTION (deepfake/synthetic image check)
   Uses a pretrained Hugging Face image classification model to
   estimate whether an image was AI-generated (e.g. by Midjourney,
   DALL-E, Stable Diffusion) vs. a real photograph.

   First run downloads the model (~1-2 GB) — do this well before
   your demo, not during it.

2. REVERSE IMAGE CONTEXT CHECK
   The most common form of real-world image misinformation isn't a
   fake photo — it's a REAL, unaltered photo reused with a false
   caption (e.g. an old disaster photo relabeled as breaking news).
   This check searches the web for other appearances of the image to
   see if it's being reused out of its original context.

   Requires a free/trial SerpApi key: https://serpapi.com/
   Set as an environment variable: SERPAPI_KEY

Install:
    pip install transformers torch pillow requests --break-system-packages
"""

import os
import requests

# ---------------------------------------------------------------
# 1. AI-GENERATED IMAGE DETECTION
# ---------------------------------------------------------------

# Cached at module level so the (large) model loads only once per run,
# not on every check.
_ai_detector_pipeline = None

AI_DETECTOR_MODEL = "Organika/sdxl-detector"  # pretrained AI-image classifier on Hugging Face


def _get_ai_detector():
    global _ai_detector_pipeline
    if _ai_detector_pipeline is None:
        from transformers import pipeline
        _ai_detector_pipeline = pipeline("image-classification", model=AI_DETECTOR_MODEL)
    return _ai_detector_pipeline


def detect_ai_generated(image_path: str) -> dict:
    """Estimate whether an image is AI-generated vs. a real photograph.

    Returns:
        {
            "checked": bool,
            "label": "AI_GENERATED" | "REAL" | "UNKNOWN",
            "confidence": float (0-1) or None,
            "raw": list of {label, score} from the model, or None,
            "error": str or None,
        }
    """
    try:
        classifier = _get_ai_detector()
        results = classifier(image_path)  # list of {"label": ..., "score": ...}, sorted desc

        top = results[0]
        top_label = top["label"].lower()
        confidence = float(top["score"])

        if "ai" in top_label or "fake" in top_label or "generated" in top_label or "artificial" in top_label:
            label = "AI_GENERATED"
        elif "real" in top_label or "human" in top_label or "photo" in top_label:
            label = "REAL"
        else:
            label = "UNKNOWN"

        return {
            "checked": True, "label": label, "confidence": confidence,
            "raw": results, "error": None,
        }
    except Exception as e:
        return {
            "checked": False, "label": "UNKNOWN", "confidence": None,
            "raw": None, "error": str(e),
        }


# ---------------------------------------------------------------
# 2. REVERSE IMAGE CONTEXT CHECK (via SerpApi Google Reverse Image)
# ---------------------------------------------------------------

SERPAPI_URL = "https://serpapi.com/search"


def reverse_image_search(image_url: str, api_key: str = None, timeout: int = 15) -> dict:
    """Search the web for other appearances of an image, to check for
    out-of-context reuse (a real photo captioned falsely).

    NOTE: requires a publicly accessible image URL (not a local file
    path), since the search engine has to fetch it. If you only have
    a local upload, host it somewhere temporarily or use a direct
    image URL when testing.

    Returns:
        {
            "checked": bool,
            "match_count": int,
            "sources": list[str],   # page titles/domains where a match was found
            "verdict": "reused_elsewhere" | "no_matches" | "error" | "no_api_key",
            "error": str or None,
        }
    """
    api_key = api_key or os.environ.get("SERPAPI_KEY")

    if not api_key:
        return {
            "checked": False, "match_count": 0, "sources": [],
            "verdict": "no_api_key",
            "error": "No SERPAPI_KEY set. Skipping reverse image check.",
        }

    try:
        resp = requests.get(
            SERPAPI_URL,
            params={
                "engine": "google_reverse_image",
                "image_url": image_url,
                "api_key": api_key,
            },
            timeout=timeout,
        )
        data = resp.json()

        if "error" in data:
            return {
                "checked": False, "match_count": 0, "sources": [],
                "verdict": "error", "error": data["error"],
            }

        results = data.get("image_results", [])
        match_count = len(results)
        sources = [r.get("source", r.get("title", "unknown")) for r in results[:5]]

        verdict = "reused_elsewhere" if match_count > 0 else "no_matches"

        return {
            "checked": True, "match_count": match_count, "sources": sources,
            "verdict": verdict, "error": None,
        }

    except requests.RequestException as e:
        return {
            "checked": False, "match_count": 0, "sources": [],
            "verdict": "error", "error": str(e),
        }


# ---------------------------------------------------------------
# 3. MANUAL IMAGE SEARCH LINKS
# ---------------------------------------------------------------

def manual_image_search_links() -> dict:
    """Direct links to reverse-image-search tools where a user can
    upload the SAME local image manually and search for other
    appearances of it online. Useful since automated reverse search
    needs a public URL, which a fresh local upload doesn't have.
    """
    return {
        "Google Lens": "https://lens.google.com/",
        "Google Images (upload)": "https://images.google.com/",
        "TinEye": "https://tineye.com/",
        "Yandex Images": "https://yandex.com/images/",
    }


# ---------------------------------------------------------------
# 4. COMBINED IMAGE CHECK
# ---------------------------------------------------------------

def check_image(image_path: str, caption: str = None, image_url: str = None) -> dict:
    """Run all image checks and return a combined result.

    image_path: local file path, used for AI-generated detection and
                caption consistency.
    caption: optional caption text to check against the image content
             (uses check_image_caption_match from image_caption_check.py).
    image_url: publicly accessible URL, used for reverse search (optional).
    """
    ai_result = detect_ai_generated(image_path)

    caption_result = None
    if caption:
        from image_caption_check import check_image_caption_match
        caption_result = check_image_caption_match(image_path, caption)

    reverse_result = None
    if image_url:
        reverse_result = reverse_image_search(image_url)

    return {
        "ai_detection": ai_result,
        "caption_consistency": caption_result,
        "reverse_search": reverse_result,
    }


if __name__ == "__main__":
    import sys
    if len(sys.argv) < 2:
        print("Usage: python image_check.py path/to/image.jpg [\"caption text\"] [image_url]")
        sys.exit(1)

    path = sys.argv[1]
    caption = sys.argv[2] if len(sys.argv) > 2 else None
    url = sys.argv[3] if len(sys.argv) > 3 else None

    result = check_image(path, caption, url)
    print("AI-generated detection:", result["ai_detection"])
    if result["caption_consistency"]:
        print("Caption consistency:", result["caption_consistency"])
    if result["reverse_search"]:
        print("Reverse image search:", result["reverse_search"])
