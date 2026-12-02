import streamlit as st
from rag import load_or_build_index
from llm import ask_with_rag, ask_without_rag

st.set_page_config(page_title="FirstAid Buddy", page_icon="🩹")
st.title("🩹 FirstAid Buddy")
st.caption("A first aid assistant powered by RAG over Mayo Clinic articles.")
st.warning(
    "General guidance only. In a real emergency, call your local "
    "emergency number first."
)


@st.cache_resource
def get_index():
    return load_or_build_index()


chunks, embeddings = get_index()

st.sidebar.header("Settings")
use_rag = st.sidebar.toggle("Use RAG", value=True)
top_k = st.sidebar.slider("Top-K chunks", 1, 8, 4)
st.sidebar.write(f"Knowledge base: {len(chunks)} chunks")
if st.sidebar.button("Clear chat"):
    st.session_state.messages = []

if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("sources"):
            with st.expander("Retrieved context"):
                for s in msg["sources"]:
                    st.markdown(f"**{s['source']}** (score: {s['score']:.3f})")
                    st.write(s["text"])

question = st.chat_input("Ask a first aid question...")
if question:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            if use_rag:
                answer, sources = ask_with_rag(question, chunks, embeddings, k=top_k)
            else:
                answer, sources = ask_without_rag(question), []
        st.markdown(answer)
        if sources:
            with st.expander("Retrieved context"):
                for s in sources:
                    st.markdown(f"**{s['source']}** (score: {s['score']:.3f})")
                    st.write(s["text"])

    st.session_state.messages.append(
        {"role": "assistant", "content": answer, "sources": sources}
    )