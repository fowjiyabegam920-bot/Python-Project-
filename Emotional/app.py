from transformers import pipeline
import pandas as pd
import streamlit as st

# model load
classifier = pipeline("sentiment-analysis")

st.title("Instagram Comment Sentiment Analyzer 💬")

# user input
text = st.text_input("Enter your comment")

if text:
    result = classifier(text)[0]
    
    st.write("### Result:")
    st.write("Sentiment:", result['label'])
    st.write("Confidence:", result['score'])