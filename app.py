"""
app.py
--------
Streamlit UI for the Fake News Detector — a 3-part multimodal system:

PART 1: News Headline Verification
    Enter a claim -> TRUE / FALSE / MISLEADING / UNVERIFIED + confidence score.

PART 2: Confidence Score + Manual Verification
    Every result includes direct links to fact-checking / news sites
    so the user can verify the claim themselves, and explore full context.

PART 3: Image-Based News & Caption Verification
    Upload an image + its caption -> checks whether the image actually
    matches the caption (CLIP-based semantic match), and lets the user
    reverse-search the image to see its original context elsewhere.

Run:
    streamlit run app.py

For live text verification, set your NewsAPI key:
    export NEWSAPI_KEY="your_key_here"     (macOS/Linux)
    setx NEWSAPI_KEY "your_key_here"        (Windows, restart terminal)
Free key: https://newsapi.org/register

For automated reverse image search, set a SerpApi key:
    export SERPAPI_KEY="your_key_here"
Free/trial key: https://serpapi.com/
(Manual reverse-search links work without any key.)
"""

import os
import tempfile
import streamlit as st

from predict import load_model, predict_news

st.set_page_config(page_title="Fake News Detector", page_icon="📰", layout="centered")

st.title("📰 Fake News & Image-Context Detector")
st.write(
    "A multimodal verification system: check **news claims** and "
    "**image/caption authenticity** using multiple independent signals — "
    "a trained ML model, live source cross-checking, and CLIP-based "
    "image-text matching — plus direct links to verify everything yourself."
)

has_newsapi_key = bool(os.environ.get("NEWSAPI_KEY"))
has_serpapi_key = bool(os.environ.get("SERPAPI_KEY"))

tab_text, tab_image = st.tabs(["📝 Part 1+2: Verify a Headline", "🖼️ Part 3: Verify an Image + Caption"])

# =====================================================================
# PART 1 + 2: TEXT VERIFICATION + CONFIDENCE + MANUAL LINKS
# =====================================================================
with tab_text:
    if not has_newsapi_key:
        st.info(
            "ℹ️ No `NEWSAPI_KEY` found — live verification is disabled and this "
            "will fall back to the ML model alone, which only reflects patterns "
            "from its 2016-17 US-centric training data. "
            "[Get a free key](https://newsapi.org/register) and set it as an "
            "environment variable to enable full hybrid checking."
        )

    try:
        model, vectorizer = load_model()
        model_loaded = True
    except FileNotFoundError:
        model_loaded = False
        st.error(
            "Model files not found. Run `python train.py` first to generate "
            "`model.pkl` and `vectorizer.pkl`."
        )

    user_input = st.text_area(
        "Enter a news headline or claim:", height=150,
        placeholder="Paste a headline or claim here..."
    )

    if st.button("Verify Claim", type="primary", disabled=not model_loaded):
        if not user_input.strip():
            st.warning("Please enter some text first.")
        else:
            with st.spinner("Checking style patterns and live sources..."):
                result = predict_news(user_input, model, vectorizer, use_verification=has_newsapi_key)

            final = result["final_label"]
            conf = result["confidence_pct"]

            verdict_display = {
                "TRUE": ("✅", "success", "TRUE"),
                "FALSE": ("🚨", "error", "FALSE"),
                "MISLEADING": ("⚠️", "warning", "MISLEADING"),
                "UNVERIFIED": ("❓", "warning", "UNVERIFIED"),
            }
            icon, style, label_text = verdict_display.get(final, ("❓", "warning", final))

            # --- headline result ---
            col1, col2 = st.columns([3, 1])
            with col1:
                getattr(st, style)(f"{icon} **{label_text}**")
            with col2:
                st.metric("Confidence", f"{conf}%")

            st.caption(result["final_reasoning"])

            with st.expander("See detailed breakdown"):
                st.markdown(f"**ML style model:** {result['ml_label']}")
                if result["ml_score"] is not None:
                    st.caption(f"Raw model score: {result['ml_score']:.3f} (further from 0 = more confident)")

                v = result["verification"]
                if v and v.get("checked"):
                    st.markdown(f"**Live verification:** {v['verdict']}")
                    st.caption(f"Search query used: \"{v['query']}\"")
                    st.caption(f"{v['article_count']} articles found, {v['trusted_count']} from trusted sources")
                    if v["sources"]:
                        st.caption("Sources: " + ", ".join(v["sources"]))
                elif v:
                    st.markdown(f"**Live verification:** not available ({v.get('error', 'unknown reason')})")
                    st.caption(f"Search query attempted: \"{v.get('query', '')}\"")

            # --- PART 2: manual verification links (always shown) ---
            st.markdown("**🔍 Verify this yourself:**")
            st.caption("Explore the full context behind this claim on trusted sites:")
            link_cols = st.columns(len(result["manual_links"]))
            for i, (name, url) in enumerate(result["manual_links"].items()):
                with link_cols[i]:
                    st.link_button(name, url, use_container_width=True)

# =====================================================================
# PART 3: IMAGE-BASED NEWS & CAPTION VERIFICATION
# =====================================================================
with tab_image:
    st.write(
        "Upload an image **and** the caption/claim being made about it. "
        "This checks whether the image actually matches the caption, or "
        "whether it's an old/unrelated photo being passed off as current."
    )
    st.caption(
        "Example: an old flood photo uploaded with the caption "
        "\"Today's flood in Delhi\" — this checks whether the image "
        "content is consistent with that claim, and lets you search for "
        "where else the image has appeared."
    )

    if not has_serpapi_key:
        st.info(
            "ℹ️ No `SERPAPI_KEY` found — automated reverse image search is "
            "disabled (manual search links below still work). "
            "[Get a free/trial key](https://serpapi.com/) to enable it."
        )

    uploaded_image = st.file_uploader("Upload an image", type=["jpg", "jpeg", "png", "webp"])
    caption_input = st.text_input(
        "Caption / claim associated with this image:",
        placeholder="e.g. \"Today's flood in Delhi\""
    )

    if uploaded_image is not None:
        st.image(uploaded_image, caption="Uploaded image", use_container_width=True)

        if st.button("Verify Image + Caption", type="primary"):
            with tempfile.NamedTemporaryFile(delete=False, suffix=".jpg") as tmp:
                tmp.write(uploaded_image.getvalue())
                tmp_path = tmp.name

            # --- Caption-match check (Part 3, core feature) ---
            if caption_input.strip():
                with st.spinner("Checking whether the image matches the caption (first run loads the model, ~1 min)..."):
                    from image_caption_check import check_image_caption_match
                    match_result = check_image_caption_match(tmp_path, caption_input)

                if match_result["checked"]:
                    if match_result["verdict"] == "match":
                        st.success(
                            f"✅ **Image content is consistent with the caption** "
                            f"(match score: {match_result['match_pct']}%)"
                        )
                    elif match_result["verdict"] == "mismatch":
                        st.error(
                            f"🚨 **Image content does NOT appear to match the caption** "
                            f"(match score: {match_result['match_pct']}%). This may be an "
                            f"old or unrelated image reused with a misleading caption."
                        )
                    else:
                        st.warning(
                            f"⚠️ **Uncertain match** (match score: {match_result['match_pct']}%) "
                            f"— borderline result, verify manually below."
                        )
                else:
                    st.warning(f"Caption-match check unavailable: {match_result['error']}")
                    st.caption(
                        "First-time setup needs `pip install transformers torch` — "
                        "a large download, run it well ahead of your demo."
                    )
            else:
                st.info("💡 Add a caption above to check whether the image actually matches it.")

            # --- AI-generated check (secondary signal) ---
            with st.spinner("Checking if the image is AI-generated..."):
                from image_check import detect_ai_generated
                ai_result = detect_ai_generated(tmp_path)

            if ai_result["checked"]:
                with st.expander("Also checked: AI-generated image detection"):
                    if ai_result["label"] == "AI_GENERATED":
                        st.error(f"🤖 Likely AI-generated (confidence: {ai_result['confidence']:.1%})")
                    elif ai_result["label"] == "REAL":
                        st.success(f"📷 Likely a real photograph (confidence: {ai_result['confidence']:.1%})")
                    else:
                        st.warning("Inconclusive.")

            # --- Automated reverse image search, if key available ---
            if has_serpapi_key:
                st.caption(
                    "Note: automated reverse search needs a public image URL, so "
                    "it works best on images already posted online."
                )

            # --- PART 2 equivalent for images: manual search links ---
            st.markdown("**🔍 Search this image yourself:**")
            st.caption(
                "Upload the same image here to find related news articles, "
                "previous appearances, its original context, and fact-checks:"
            )
            from image_check import manual_image_search_links
            img_links = manual_image_search_links()
            img_link_cols = st.columns(len(img_links))
            for i, (name, url) in enumerate(img_links.items()):
                with img_link_cols[i]:
                    st.link_button(name, url, use_container_width=True)

st.divider()
st.caption(
    "Part 1: TF-IDF + Passive Aggressive Classifier (Kaggle ISOT dataset, 2016-17) "
    "+ live verification via NewsAPI. Part 3: CLIP-based zero-shot image-caption "
    "matching + AI-image detection + reverse image search."
)
