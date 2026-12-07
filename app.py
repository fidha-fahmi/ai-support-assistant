import json
import os

import streamlit as st

from core import analyze, load_chunks, provider_name

st.set_page_config(page_title="AI Support Assistant", page_icon="💬", layout="wide")
st.title("💬 AI Support Assistant for Small Businesses")
st.caption("Classifies customer messages, drafts replies from the business's own documents, "
           "and escalates to a human when it is not sure.")

here = os.path.dirname(__file__)

with st.sidebar:
    st.header("1. Knowledge base")
    uploaded = st.file_uploader("Upload FAQ / policy (.md or .txt)", type=["md", "txt"])
    if uploaded:
        faq_text = uploaded.read().decode("utf-8")
    else:
        faq_text = open(os.path.join(here, "faq.md"), encoding="utf-8").read()
        st.info("Using the sample clinic FAQ.")
    chunks = load_chunks(faq_text)
    st.write(f"{len(chunks)} sections loaded")
    st.caption("Sections must start with '## ' headings.")
    st.header("AI model")
    st.write(provider_name())

samples = json.load(open(os.path.join(here, "test_messages.json"), encoding="utf-8"))

st.header("2. Customer message")
choice = st.selectbox("Try a sample message", ["(write my own)"] + [s["message"] for s in samples])
message = st.text_area("Message", value="" if choice == "(write my own)" else choice, height=100)

if st.button("Analyze", type="primary") and message.strip():
    if not (os.getenv("GEMINI_API_KEY") or os.getenv("ANTHROPIC_API_KEY")):
        st.error("Set GEMINI_API_KEY (free) or ANTHROPIC_API_KEY first.")
        st.stop()
    with st.spinner("Thinking..."):
        try:
            r = analyze(message, chunks)
        except Exception as e:
            st.error(f"The AI call failed: {e}")
            st.stop()

    st.header("3. Result")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Category", r.get("category", "-"))
    c2.metric("Urgency", r.get("urgency", "-"))
    c3.metric("Confidence", f"{r['confidence']:.0%}")
    c4.metric("Action", "Human review" if r["escalate"] else "Safe to send")

    if r["escalate"]:
        st.warning("Escalated to a human: the answer is missing, confidence is low, the case is urgent, or it needs a clinician's judgement.")
    else:
        st.success("The reply is fully supported by the knowledge base.")

    st.subheader("Drafted reply")
    st.text_area("Reply", value=r.get("reply", ""), height=140, label_visibility="collapsed")
    st.caption(f"Source section: **{r.get('source_section', 'none')}**  |  Why: {r.get('reasoning', '')}")

    with st.expander("How the system found the answer (retrieved sections)"):
        for c in r["retrieved"]:
            st.markdown(f"**{c['title']}** (similarity {c['score']:.2f})")
            st.write(c["body"])
