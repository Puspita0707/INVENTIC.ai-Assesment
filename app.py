import streamlit as st
from analyzer import BookAnalyzerLLM

st.set_page_config(page_title="📚 Book Analyzer", layout="centered")

st.title("📚 AI Book Analyzer")
st.write("Analyze your passage and get emotion + summary + book recommendations")

# Load model once
@st.cache_resource
def load_model():
    return BookAnalyzerLLM()

analyzer = load_model()

# Text input
user_input = st.text_area("Enter your passage here:", height=200)

if st.button("Analyze"):
    if user_input.strip():
        with st.spinner("Analyzing..."):
            result = analyzer.analyze_passage(user_input)

        st.subheader("📊 Analysis Result")
        st.write("**Word Count:**", result["word_count"])
        st.write("**Emotion:**", result["emotion"])

        st.subheader("📖 Recommended Books")
        for book in result["possible_books"]:
            st.write("-", book)

        st.subheader("📝 Summary")
        st.write(result["summary"])

    else:
        st.warning("Please enter some text first.")
