import streamlit as st

st.title("AI Government Scheme Assistant")

st.write(
    "Find schemes using AI + RAG"
)

from rag_pipeline import generate_response

query = st.text_area(
    "Enter applicant details"
)

if st.button("Find Schemes"):

    with st.spinner("Generating AI response..."):

        answer = generate_response(query)

        st.write(answer)