from __future__ import annotations

import os
import requests
import streamlit as st

API_BASE_URL = os.getenv("LEGALLENS_API_URL", "http://127.0.0.1:8000")

st.set_page_config(page_title="LegalLens", page_icon="⚖️", layout="wide")
st.title("LegalLens — Grounded Legal & Policy Q&A")
st.caption("Upload policy/legal documents and ask grounded questions with page citations.")

with st.sidebar:
    st.header("Backend Status")
    try:
        health_resp = requests.get(f"{API_BASE_URL}/health", timeout=3)
        if health_resp.ok:
            st.success("API Connected")
            st.json(health_resp.json())
        else:
            st.warning(f"API returned {health_resp.status_code}")
    except requests.RequestException:
        st.error(f"Cannot reach API at {API_BASE_URL}")

    st.header("1. Upload Document")
    uploaded_file = st.file_uploader("Choose a .txt or .pdf file", type=["txt", "pdf"])
    if uploaded_file is not None and st.button("Index Document"):
        try:
            resp = requests.post(
                f"{API_BASE_URL}/upload",
                files={"file": (uploaded_file.name, uploaded_file.getvalue())},
                timeout=30,
            )
            if resp.ok:
                st.success("Document indexed")
                st.json(resp.json())
            else:
                st.error(resp.json().get("detail", resp.text))
        except requests.RequestException as exc:
            st.error(f"Upload failed: {exc}")

st.header("2. Ask a Question")
question = st.text_input("Question", placeholder="What is the notice period for termination?")
top_k = st.slider("Top-K passages", min_value=1, max_value=8, value=3)

if st.button("Ask LegalLens"):
    if not question.strip():
        st.warning("Please enter a question first.")
    else:
        try:
            resp = requests.post(
                f"{API_BASE_URL}/query",
                json={"question": question.strip(), "top_k": top_k},
                timeout=30,
            )
            if resp.ok:
                data = resp.json()
                st.subheader("Answer")
                st.write(data["answer"])
                st.caption(
                    f"Grounded: {data['has_sufficient_evidence']} | "
                    f"Latency: {data['latency_ms']} ms | "
                    f"Request ID: {data['request_id']}"
                )
                if data.get("injection_warnings"):
                    st.warning("Prompt-injection warnings detected and excluded:")
                    for w in data["injection_warnings"]:
                        st.write(f"- {w}")
                if data.get("citations"):
                    st.subheader("Citations")
                    for c in data["citations"]:
                        st.markdown(f"**{c['document_name']} (Page {c['page_number']})** — `{c['chunk_id']}`")
                        st.write(c["excerpt"])
            else:
                st.error(resp.json().get("detail", resp.text))
        except requests.RequestException as exc:
            st.error(f"Query failed: {exc}")