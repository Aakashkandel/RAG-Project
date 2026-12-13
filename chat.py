"""Step 2: chat UI. Finds the most relevant chunks for a question and asks the LLM to answer from them."""
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_openai import ChatOpenAI, OpenAIEmbeddings

BASE = Path(__file__).resolve().parent
load_dotenv(BASE / ".env")

st.title("📚 Chat with your documents")

if not (BASE / "chroma_db").exists():
    st.error("No index yet. Run `python ingest.py` first.")
    st.stop()


@st.cache_resource
def load():
    db = Chroma(persist_directory=str(BASE / "chroma_db"),
                embedding_function=OpenAIEmbeddings(model="text-embedding-3-small"))
    return db, ChatOpenAI(model="gpt-4o-mini", temperature=0)


db, llm = load()

if "history" not in st.session_state:
    st.session_state.history = []
for role, text in st.session_state.history:
    st.chat_message(role).write(text)

if question := st.chat_input("Ask something about your documents..."):
    st.chat_message("user").write(question)
    docs = db.similarity_search(question, k=4)                       # 1. retrieve
    context = "\n\n".join(d.page_content for d in docs)
    prompt = (f"Answer using only the context below. If the answer is not there, say so.\n\n"
              f"Context:\n{context}\n\nQuestion: {question}")
    answer = llm.invoke(prompt).content                              # 2. generate
    with st.chat_message("assistant"):
        st.write(answer)
        with st.expander("Sources"):
            for d in docs:
                st.write(f"- {Path(d.metadata.get('source', '?')).name}, page {d.metadata.get('page', 0) + 1}")
    st.session_state.history += [("user", question), ("assistant", answer)]
