import streamlit as st
import joblib
import re
import matplotlib.pyplot as plt

st.set_page_config(page_title="Movie Review Sentiment", page_icon="🎬", layout="wide")


def clean_text(text):
    text = re.sub(r'<.*?>', ' ', text)
    text = re.sub(r'[^a-zA-Z\s]', ' ', text)
    text = re.sub(r'\s+', ' ', text).strip().lower()
    return text


@st.cache_resource
def load_artifacts():
    model = joblib.load('models/sentiment_model.pkl')
    vectorizer = joblib.load('models/tfidf_vectorizer.pkl')
    return model, vectorizer


st.title("🎬 Movie Review Sentiment Analyzer")
st.caption("TF-IDF + Linear Model trained on 50,000 real IMDb reviews")

model, vectorizer = load_artifacts()

tab1, tab2 = st.tabs(["✍️ Analyze a Review", "📊 Model Insights"])

with tab1:
    default_text = "This movie was an absolute masterpiece. The performances were incredible and the story kept me on the edge of my seat the entire time."
    review = st.text_area("Enter a movie review:", value=default_text, height=150)

    examples = st.columns(3)
    if examples[0].button("😊 Positive example"):
        review = "One of the best films I've seen this year. Brilliant direction, stunning visuals, and a gripping story."
        st.session_state.review = review
    if examples[1].button("😐 Mixed example"):
        review = "The acting was decent but the plot dragged on and the ending felt rushed and unsatisfying."
        st.session_state.review = review
    if examples[2].button("😞 Negative example"):
        review = "Terrible movie. Wooden acting, a nonsensical plot, and easily one of the worst films I've watched."
        st.session_state.review = review

    if 'review' in st.session_state:
        review = st.session_state.review

    if st.button("🔍 Analyze Sentiment", type="primary"):
        cleaned = clean_text(review)
        vec = vectorizer.transform([cleaned])
        pred = model.predict(vec)[0]
        proba = model.predict_proba(vec)[0]

        st.divider()
        col1, col2 = st.columns(2)
        with col1:
            if pred == 1:
                st.success(f"### 😊 Positive Sentiment")
            else:
                st.error(f"### 😞 Negative Sentiment")
        with col2:
            st.metric("Confidence", f"{max(proba):.1%}")

        fig, ax = plt.subplots(figsize=(6, 1.5))
        ax.barh(['Negative', 'Positive'], [proba[0], proba[1]], color=['#E63946', '#2A9D8F'])
        ax.set_xlim(0, 1)
        for i, v in enumerate(proba):
            ax.text(v + 0.02, i, f"{v:.1%}", va='center')
        st.pyplot(fig)

with tab2:
    st.subheader("What words drive the model's predictions?")
    st.image('images/predictive_words.png', use_container_width=True)

    st.subheader("Word Clouds by Sentiment")
    st.image('images/wordclouds.png', use_container_width=True)

    st.subheader("Model Comparison")
    st.image('images/model_comparison.png', use_container_width=True)

st.sidebar.header("About")
st.sidebar.info(
    "This app uses TF-IDF (unigrams + bigrams) with a linear classifier trained on the "
    "real IMDb 50K movie review dataset (perfectly balanced positive/negative). "
    "See the notebook for full methodology and model comparison."
)
