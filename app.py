import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# 1. Collect FAQs
faqs = [
    {"question": "How do I reset my password?",           "answer": "Click 'Forgot Password' at login."},
    {"question": "Where can I find my order history?",    "answer": "Go to Account > Orders Section."},
    {"question": "What is your refund policy?",           "answer": "Refunds are available within 30 days."},
    {"question": "How do I contact support?",             "answer": "Email us at help@example.com."}
]

# 2. Preprocess questions (lowercase)
questions = [f["question"].lower() for f in faqs]

# 3. Fit TF-IDF vectorizer on FAQ questions
vectorizer = TfidfVectorizer().fit(questions)
faq_vectors = vectorizer.transform(questions)

def get_answer(user_q):
    user_q = user_q.lower()
    user_vec = vectorizer.transform([user_q])
    sims = cosine_similarity(user_vec, faq_vectors).flatten()
    best_idx = sims.argmax()
    return faqs[best_idx]["answer"]

# 4. Simple Streamlit chat UI
st.title("Simple FAQ Chatbot")
user_q = st.text_input("Ask a question:")

if st.button("Get Answer"):
    if user_q.strip():
        st.success(get_answer(user_q))
    else:
        st.warning("Please enter your question.")
        
