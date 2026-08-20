"""
image_caption_check.py
--------------------------
PART 3 of the project: Image-Based News & Caption Verification.

Checks whether an uploaded image actually matches its claimed caption,
e.g. catching cases like an old flood photo relabeled "Today's flood
in Delhi." This is the well-studied "out-of-context (OOC) multimodal
misinformation" problem — see NewsCLIPpings (Luo et al. 2021) and
COSMOS (Aneja et al. 2021/2023) for the published research this
approach is based on.

Rather than training a new model on those datasets (which needs GPU
time and days most hackathon teams don't have), this uses a
PRETRAINED CLIP model zero-shot: CLIP embeds both the image and the
caption text into the same vector space, and cosine similarity between
them tells you how well they actually match. Multiple published papers
in this space use exactly this "multimodal embedding similarity" as
their core signal (see README for citations).

Combined with reverse_image_search() from image_check.py, this gives
two signals:
    1. Does the image semantically match the caption? (CLIP similarity)
    2. Has this image appeared elsewhere, with a different caption/date?
       (reverse search)

Install:
    pip install transformers torch pillow --break-system-packages
"""

from PIL import Image

_clip_model = None
_clip_processor = None

CLIP_MODEL_NAME = "openai/clip-vit-base-patch32"

# Below this cosine similarity, treat the image and caption as likely mismatched.
# CLIP similarity for genuinely matching image/caption pairs is typically
# well above this; unrelated pairs typically fall below it.
MISMATCH_THRESHOLD = 0.22
LOW_CONFIDENCE_MARGIN = 0.05  # how close to the threshold counts as "uncertain"


def _get_clip():
    global _clip_model, _clip_processor
    if _clip_model is None:
        from transformers import CLIPModel, CLIPProcessor
        _clip_model = CLIPModel.from_pretrained(CLIP_MODEL_NAME)
        _clip_processor = CLIPProcessor.from_pretrained(CLIP_MODEL_NAME)
    return _clip_model, _clip_processor


def check_image_caption_match(image_path: str, caption: str) -> dict:
    """Estimate whether an image and its caption actually match.

    Returns:
        {
            "checked": bool,
            "similarity": float (0-1) or None,     # raw CLIP cosine similarity
            "match_pct": float (0-100) or None,     # rescaled for display
            "verdict": "match" | "mismatch" | "uncertain",
            "error": str or None,
        }
    """
    if not caption or not caption.strip():
        return {
            "checked": False, "similarity": None, "match_pct": None,
            "verdict": "uncertain", "error": "No caption provided to compare against.",
        }

    try:
        import torch

        model, processor = _get_clip()
        image = Image.open(image_path).convert("RGB")

        inputs = processor(text=[caption], images=image, return_tensors="pt", padding=True, truncation=True)
        with torch.no_grad():
            outputs = model(**inputs)

        # image_embeds and text_embeds are already normalized by CLIP internally
        # when using logits_per_image, but compute cosine similarity explicitly
        # for a clean 0-1-ish value.
        image_embeds = outputs.image_embeds / outputs.image_embeds.norm(dim=-1, keepdim=True)
        text_embeds = outputs.text_embeds / outputs.text_embeds.norm(dim=-1, keepdim=True)
        similarity = float((image_embeds @ text_embeds.T).squeeze().item())

        # CLIP cosine similarities for image-text pairs typically range
        # roughly 0.15 (unrelated) to 0.35+ (strong match); rescale loosely
        # for a more intuitive 0-100 display value.
        match_pct = max(0.0, min(100.0, (similarity - 0.10) / (0.35 - 0.10) * 100))

        if similarity < MISMATCH_THRESHOLD - LOW_CONFIDENCE_MARGIN:
            verdict = "mismatch"
        elif similarity < MISMATCH_THRESHOLD + LOW_CONFIDENCE_MARGIN:
            verdict = "uncertain"
        else:
            verdict = "match"

        return {
            "checked": True, "similarity": round(similarity, 4),
            "match_pct": round(match_pct, 1), "verdict": verdict, "error": None,
        }

    except Exception as e:
        return {
            "checked": False, "similarity": None, "match_pct": None,
            "verdict": "uncertain", "error": str(e),
        }


if __name__ == "__main__":
    import sys
    if len(sys.argv) < 3:
        print('Usage: python image_caption_check.py path/to/image.jpg "the caption text"')
        sys.exit(1)

    path = sys.argv[1]
    caption = " ".join(sys.argv[2:])
    result = check_image_caption_match(path, caption)
    print(result)
