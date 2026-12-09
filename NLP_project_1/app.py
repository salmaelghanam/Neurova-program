import os
import sys

import streamlit as st

# make sure the project folder (this file's folder) is importable
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from main import analyze  # language detection + routing + sentiment

st.set_page_config(page_title="Neurova AI - Multilingual Sentiment", page_icon="🧠", layout="centered")

st.title("🧠 Neurova AI: Multilingual Sentiment Analysis")
st.caption("Classical NLP pipeline: language detection, then a language-specific sentiment model.")

text = st.text_area("Enter your text (Arabic or English):", height=150,
                    placeholder="e.g. الخدمة ممتازة والتوصيل سريع   /   This movie was great")

if st.button("Analyze", type="primary"):
    if not text.strip():
        st.warning("Please enter some text first.")
    else:
        with st.spinner("Analyzing..."):
            result = analyze(text)

        st.subheader("Result")
        st.markdown("**User Text**")
        st.info(result["User Text"])

        col1, col2 = st.columns(2)
        with col1:
            st.markdown("**Language**")
            st.success(result["Language"])
        with col2:
            st.markdown("**Sentiment Classification**")
            sentiment = result["Sentiment Classification"]
            if sentiment == "Positive":
                st.success(sentiment)
            elif sentiment == "Negative":
                st.error(sentiment)
            else:
                st.warning(sentiment)
