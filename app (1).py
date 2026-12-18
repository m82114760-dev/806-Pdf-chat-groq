import streamlit as st
from groq import Groq
from pypdf import PdfReader
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

st.set_page_config(page_title="Chat with your PDF", page_icon="📄", layout="wide")


def get_groq_client() -> Groq | None:
    """Create a Groq client using Streamlit secrets without hardcoding the key."""
    api_key = st.secrets.get("GROQ_API_KEY", "").strip()
    if not api_key:
        return None
    return Groq(api_key=api_key)


@st.cache_data(ttl=3600, show_spinner=False)
def fetch_chat_models(api_key: str) -> list[str]:
    """Fetch active chat model IDs dynamically from the Groq API."""
    client = Groq(api_key=api_key)
    models_resp = client.models.list()
    model_ids = []
    for m in models_resp.data:
        mid = getattr(m, "id", "")
        # Exclude audio/whisper/guard/tts utility models when building chat dropdown
        if mid and not any(tag in mid.lower() for tag in ("whisper", "guard", "tts", "playai")):
            model_ids.append(mid)
    model_ids.sort()
    # Prefer llama-3.3-70b-versatile at the front if present
    preferred = "llama-3.3-70b-versatile"
    if preferred in model_ids:
        model_ids.remove(preferred)
        model_ids.insert(0, preferred)
    return model_ids


def extract_chunks(uploaded_file, chunk_size: int = 1000, overlap: int = 150) -> list[dict]:
    """Extract text page-by-page and split into overlapping chunks with page numbers."""
    reader = PdfReader(uploaded_file)
    chunks = []
    for page_idx, page in enumerate(reader.pages, start=1):
        text = (page.extract_text() or "").strip()
        if not text:
            continue
        start = 0
        while start < len(text):
            end = start + chunk_size
            piece = text[start:end].strip()
            if piece:
                chunks.append({"page": page_idx, "text": piece})
            start += max(1, chunk_size - overlap)
    return chunks


def retrieve_top_chunks(question: str, chunks: list[dict], top_k: int = 4) -> list[dict]:
    """Rank PDF chunks by TF-IDF cosine similarity against the user's question."""
    corpus = [c["text"] for c in chunks]
    vectorizer = TfidfVectorizer(stop_words="english")
    matrix = vectorizer.fit_transform(corpus + [question])
    scores = cosine_similarity(matrix[-1], matrix[:-1]).flatten()
    ranked_indices = scores.argsort()[::-1][:top_k]
    return [chunks[i] for i in ranked_indices if scores[i] > 0]


st.title("📄 Chat with your PDF")
st.caption("Answers are grounded strictly in your uploaded PDF using TF-IDF retrieval + Groq.")

client = get_groq_client()
if client is None:
    st.error(
        "Missing **GROQ_API_KEY**. Add `GROQ_API_KEY = \"gsk_...\"` to "
        "`.streamlit/secrets.toml` locally or to **Settings → Secrets** on Streamlit Community Cloud."
    )
    st.stop()

api_key = st.secrets["GROQ_API_KEY"].strip()

# Sidebar controls
with st.sidebar:
    st.header("Setup")
    uploaded_pdf = st.file_uploader("Upload one PDF", type=["pdf"])

    try:
        model_options = fetch_chat_models(api_key)
    except Exception as exc:
        st.warning(f"Could not fetch live models ({exc}). Using fallback model.")
        model_options = ["llama-3.3-70b-versatile"]

    selected_model = st.selectbox("Groq Model", options=model_options, index=0)
    temperature = st.slider("Temperature", min_value=0.0, max_value=1.0, value=0.2, step=0.1)

    if st.button("Clear chat", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

# Initialize or reset chat when a new PDF is uploaded
file_signature = f"{uploaded_pdf.name}:{uploaded_pdf.size}" if uploaded_pdf else None
if st.session_state.get("file_signature") != file_signature:
    st.session_state.file_signature = file_signature
    st.session_state.messages = []
    st.session_state.chunks = []

    if uploaded_pdf is not None:
        with st.spinner("Reading PDF..."):
            chunks = extract_chunks(uploaded_pdf)
        if not chunks:
            st.error(
                "No readable text was found in this PDF. It may be a scanned image or "
                "password-protected file—try a text-based PDF."
            )
            st.stop()
        st.session_state.chunks = chunks
        st.success(f"Loaded **{uploaded_pdf.name}** ({len(chunks)} chunks indexed).")

if not uploaded_pdf:
    st.info("Upload a PDF from the sidebar to start chatting.")
    st.stop()

# Render existing chat history
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("sources"):
            with st.expander("Pages used"):
                for src in msg["sources"]:
                    st.markdown(f"**Page {src['page']}:** {src['text'][:350]}...")

# Chat input
question = st.chat_input("Ask a question about the uploaded PDF...")
if question:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    relevant_chunks = retrieve_top_chunks(question, st.session_state.chunks, top_k=4)
    if not relevant_chunks:
        answer = "I could not find relevant information in the uploaded PDF to answer that question."
        sources = []
    else:
        context_block = "\n\n".join(
            f"[Page {c['page']}] {c['text']}" for c in relevant_chunks
        )
        system_prompt = (
            "You are a strict PDF Q&A assistant. Answer ONLY using the provided PDF excerpts. "
            "Always cite the exact page number(s) used (e.g., Page 2). "
            "If the answer is not explicitly in the excerpts, reply: "
            "'I cannot find the answer to that in the uploaded PDF.' Do not guess or use outside knowledge."
        )
        user_prompt = f"PDF Excerpts:\n{context_block}\n\nQuestion: {question}"

        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                completion = client.chat.completions.create(
                    model=selected_model,
                    temperature=temperature,
                    messages=[
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_prompt},
                    ],
                )
                answer = completion.choices[0].message.content or ""
                st.markdown(answer)
                with st.expander("Pages used"):
                    for src in relevant_chunks:
                        st.markdown(f"**Page {src['page']}:** {src['text'][:350]}...")
        sources = relevant_chunks

    st.session_state.messages.append(
        {"role": "assistant", "content": answer, "sources": sources}
    )
