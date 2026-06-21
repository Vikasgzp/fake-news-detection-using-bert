import streamlit as st
import torch
import faiss
import pickle
import numpy as np

from sentence_transformers import SentenceTransformer

from transformers import (
    BertTokenizer,
    BertForSequenceClassification
)

# =========================================================
# PAGE CONFIG
# =========================================================

st.set_page_config(
    page_title="Fake News AI Detector",
    page_icon="📰",
    layout="wide"
)

# =========================================================
# CUSTOM CSS
# =========================================================

st.markdown("""
<style>

@import url('https://fonts.googleapis.com/css2?family=Poppins:wght@300;400;500;600;700&display=swap');

html, body {
    font-family: 'Poppins', sans-serif;
}

/* Main Background */

.stApp {
    background: linear-gradient(
        135deg,
        #020617 0%,
        #0f172a 45%,
        #111827 100%
    );
    color: white;
}

/* Reduce Top Spacing */

.block-container {
    padding-top: 2rem;
}

/* Hero Container */

.main-container {
    background: rgba(255, 255, 255, 0.06);
    padding: 2rem;
    border-radius: 24px;
    backdrop-filter: blur(14px);
    border: 1px solid rgba(255,255,255,0.08);
    box-shadow: 0 8px 32px rgba(0,0,0,0.35);
    margin-bottom: 30px;
}

/* Hero Title */

.hero-title {
    font-size: 3.5rem;
    font-weight: 700;
    text-align: center;
    background: linear-gradient(to right, #38bdf8, #818cf8);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    margin-bottom: 10px;
}

/* Subtitle */

.hero-subtitle {
    text-align: center;
    font-size: 1.1rem;
    color: #cbd5e1;
    margin-bottom: 10px;
}

/* Text Area */

.stTextArea textarea {
    background-color: rgba(15, 23, 42, 0.95) !important;
    color: #ffffff !important;
    -webkit-text-fill-color: #ffffff !important;

    border-radius: 16px !important;
    border: 1px solid rgba(255,255,255,0.15) !important;

    padding: 18px !important;
    font-size: 16px !important;
    line-height: 1.7 !important;

    caret-color: #ffffff !important;
}

/* Placeholder */

.stTextArea textarea::placeholder {
    color: #94a3b8 !important;
    opacity: 1 !important;
}

/* Focus */

.stTextArea textarea:focus {
    border: 1px solid #3b82f6 !important;
    box-shadow: 0 0 12px rgba(59,130,246,0.4) !important;
    outline: none !important;
}

/* Prevent Streamlit Override */

textarea {
    color: white !important;
    -webkit-text-fill-color: white !important;
}

/* Sidebar */

section[data-testid="stSidebar"] {
    background: rgba(255,255,255,0.04);
    border-right: 1px solid rgba(255,255,255,0.08);
}

/* Sidebar Text */

section[data-testid="stSidebar"] * {
    color: white !important;
}

/* Cards */

.example-box {
    background: rgba(255,255,255,0.06);
    padding: 16px;
    border-radius: 16px;
    margin-bottom: 14px;
    border: 1px solid rgba(255,255,255,0.08);
    transition: 0.3s;
    line-height: 1.7;
}

.example-box:hover {
    transform: translateY(-2px);
    background: rgba(255,255,255,0.08);
}

/* Buttons */

.stButton > button {
    width: 100%;
    background: linear-gradient(90deg, #2563eb, #7c3aed);
    color: white !important;
    border: none;
    border-radius: 14px;
    padding: 0.9rem 1rem;
    font-size: 17px;
    font-weight: 600;
    transition: 0.3s;
}

.stButton > button:hover {
    transform: scale(1.02);
    box-shadow: 0 0 25px rgba(99,102,241,0.45);
}

/* Result Cards */

.real-news {
    background: rgba(16, 185, 129, 0.15);
    border: 1px solid rgba(16, 185, 129, 0.35);
    padding: 28px;
    border-radius: 22px;
    text-align: center;
    margin-top: 25px;
    box-shadow: 0 0 20px rgba(16,185,129,0.12);
}

.fake-news {
    background: rgba(239, 68, 68, 0.15);
    border: 1px solid rgba(239, 68, 68, 0.35);
    padding: 28px;
    border-radius: 22px;
    text-align: center;
    margin-top: 25px;
    box-shadow: 0 0 20px rgba(239,68,68,0.12);
}

/* Progress Bar */

.stProgress > div > div > div > div {
    background: linear-gradient(90deg, #22c55e, #3b82f6);
}

/* Footer */

.footer {
    text-align: center;
    margin-top: 70px;
    color: #94a3b8;
    font-size: 15px;
    padding-bottom: 20px;
}

</style>
""", unsafe_allow_html=True)

# =========================================================
# LOAD MODEL
# =========================================================

device = torch.device("cpu")

@st.cache_resource
def load_model():

    model_path = "model"

    tokenizer = BertTokenizer.from_pretrained(
        model_path,
        local_files_only=True
    )

    model = BertForSequenceClassification.from_pretrained(
        model_path,
        local_files_only=True
    )

    model.to(device)

    model.eval()

    return tokenizer, model

tokenizer, model = load_model()

# =========================================================
# LOAD EMBEDDING MODEL
# =========================================================

@st.cache_resource
def load_embed_model():

    embed_model = SentenceTransformer(
        "all-MiniLM-L6-v2"
    )

    return embed_model

embed_model = load_embed_model()

# =========================================================
# LOAD FAISS INDEX
# =========================================================

@st.cache_resource
def load_faiss():

    index = faiss.read_index(
        "news_index.faiss"
    )

    with open(
        "article_mapping.pkl",
        "rb"
    ) as f:

        articles = pickle.load(f)

    return index, articles

index, articles = load_faiss()

# =========================================================
# PREDICTION FUNCTION
# =========================================================

def predict_news(text):

    inputs = tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        padding=True,
        max_length=256
    )

    inputs = {
        key: value.to(device)
        for key, value in inputs.items()
    }

    with torch.no_grad():

        outputs = model(**inputs)

        logits = outputs.logits

        prediction = torch.argmax(
            logits,
            dim=1
        ).item()

        confidence = torch.softmax(
            logits,
            dim=1
        )[0][prediction].item()

    if prediction == 1:
        label = "FAKE NEWS"
    else:
        label = "REAL NEWS"

    return label, confidence

# =========================================================
# RETRIEVE TRUSTED ARTICLES
# =========================================================

def retrieve_articles(query, k=3):

    query_embedding = embed_model.encode(
        [query],
        convert_to_numpy=True
    )

    query_embedding = np.array(
        query_embedding,
        dtype=np.float32
    )

    distances, indices = index.search(
        query_embedding,
        k
    )

    retrieved_articles = []

    for idx in indices[0]:

        retrieved_articles.append(
            articles[idx]
        )

    return retrieved_articles

# =========================================================
# SIDEBAR
# =========================================================

with st.sidebar:

    st.markdown("## 🤖 AI Features")

    st.markdown("""
- BERT NLP Model
- Deep Learning
- Transformer Architecture
- Confidence Scoring
- Real-time Detection
- RAG Retrieval System
- FAISS Vector Search
""")

    st.markdown("---")

    st.markdown("## 🚀 About Project")

    st.markdown("""
<div class="example-box">
🧠 This system uses a fine-tuned BERT Transformer model 
to analyze news content and identify whether the information 
is real or potentially fake.
</div>
""", unsafe_allow_html=True)

    st.markdown("""
<div class="example-box">
⚡ The model processes textual patterns, semantic meaning, 
and contextual relationships to generate accurate predictions 
with confidence scores.
</div>
""", unsafe_allow_html=True)

    st.markdown("""
<div class="example-box">
🔍 Integrated with RAG architecture and trusted news retrieval 
to compare news against reliable sources in real-time.
</div>
""", unsafe_allow_html=True)

# =========================================================
# HERO SECTION
# =========================================================

st.markdown("""
<div class="main-container">

<h1 class="hero-title">
📰 Fake News AI Detector
</h1>

<p class="hero-subtitle">
Detect misinformation instantly using Artificial Intelligence, BERT NLP, and RAG Technology.
</p>

</div>
""", unsafe_allow_html=True)

# =========================================================
# INPUT SECTION
# =========================================================

news_text = st.text_area(
    "📌 Enter News Article / Headline",
    height=280,
    placeholder="Paste your news article, headline, or statement here..."
)

col1, col2 = st.columns([4,1])

with col1:
    detect = st.button("🔍 Analyze News")

with col2:
    clear = st.button("🗑 Clear")

if clear:
    st.rerun()

# =========================================================
# PREDICTION
# =========================================================

if detect:

    if news_text.strip() == "":

        st.warning("⚠ Please enter some news text before analyzing.")

    else:

        with st.spinner("🧠 AI is analyzing the news content..."):

            label, confidence = predict_news(news_text)

            related_articles = retrieve_articles(news_text)

        confidence_percent = confidence * 100

        # =================================================
        # RESULT CARD
        # =================================================

        if label == "FAKE NEWS":

            st.markdown(f"""
            <div class="fake-news">
                <h1>🚨 FAKE NEWS DETECTED</h1>
                <h3>Confidence Score: {confidence_percent:.2f}%</h3>
                <p>
                This content appears suspicious or misleading based on AI analysis.
                </p>
            </div>
            """, unsafe_allow_html=True)

        else:

            st.markdown(f"""
            <div class="real-news">
                <h1>✅ REAL NEWS DETECTED</h1>
                <h3>Confidence Score: {confidence_percent:.2f}%</h3>
                <p>
                This content appears credible according to the AI model.
                </p>
            </div>
            """, unsafe_allow_html=True)

        # =================================================
        # CONFIDENCE BAR
        # =================================================

        st.markdown("<br>", unsafe_allow_html=True)

        st.subheader("📊 Confidence Meter")

        st.progress(int(confidence_percent))

        st.markdown(
            f"### 🔥 AI Confidence: {confidence_percent:.2f}%"
        )

        # =================================================
        # RAG RETRIEVED ARTICLES
        # =================================================

        st.markdown("<br><br>", unsafe_allow_html=True)

        st.subheader("📰 Trusted Related Articles")

        for i, article in enumerate(related_articles):

            st.markdown(f"""
            <div class="example-box">

            <h4>
            🔹 Related Article {i+1}
            </h4>

            <p>
            {article}
            </p>

            </div>
            """, unsafe_allow_html=True)

        # =================================================
        # EXTRA INFO
        # =================================================

        if confidence_percent < 70:

            st.warning("""
Low confidence prediction detected.  
Please verify the news using trusted sources.
""")

        else:

            st.success("""
High confidence prediction generated successfully.
""")

# =========================================================
# FOOTER
# =========================================================

st.markdown("""
<div class="footer">

<hr style="border: 1px solid rgba(255,255,255,0.08); margin-top:50px;">

<h2 style="color:white;">
🚀 Fake News Detection System
</h2>

<p>
Built with ❤️ using Streamlit, PyTorch, HuggingFace Transformers, and FAISS
</p>

<br>

<h3 style="color:#cbd5e1;">
👨‍💻 Project Team
</h3>

<p style="font-size:17px; line-height:1.9;">
<b>Vikas Kushwaha</b><br>
Mehul<br>
Sai Kiran Reddy
</p>

<br>

<p style="margin-bottom:10px;">
🔗 Connect on LinkedIn
</p>

<a href="https://www.linkedin.com/in/vikasgzp/" target="_blank" style="text-decoration:none;">

<div style="
display:inline-block;
background: linear-gradient(90deg, #0ea5e9, #2563eb);
padding: 12px 24px;
border-radius: 12px;
color: white;
font-weight: 600;
font-size: 15px;
box-shadow: 0 0 20px rgba(37,99,235,0.3);
">
Visit LinkedIn Profile
</div>

</a>

<br><br>

<p style="color:#94a3b8;">
AI Powered NLP + RAG Application © 2026
</p>

</div>
""", unsafe_allow_html=True)