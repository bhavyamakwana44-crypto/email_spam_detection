import streamlit as st
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score

# Page Configuration
st.set_page_config(
    page_title="Email Spam Detection System",
    page_icon="📧",
    layout="centered"
)

# User Interface Design
st.markdown("""
<style>
.stApp {
    background-color: #f0f4f8;
}

h1 {
    color: #17365D;
    text-align: center;
}

.stButton > button {
    background-color: #2563eb;
    color: white;
    width: 100%;
    height: 45px;
    border-radius: 8px;
    font-weight: bold;
}
</style>
""", unsafe_allow_html=True)


# Load Dataset
@st.cache_data
def load_data():

    df = pd.read_csv("dataset.csv", encoding="utf-8-sig")

    df = df[["message", "label"]].copy()

    df["message"] = df["message"].fillna("").astype(str).str.strip()
    df["label"] = df["label"].fillna("").astype(str).str.strip().str.lower()

    df = df[
        (df["message"] != "") &
        (df["label"].isin(["spam", "not spam"]))
    ]

    if df.empty or df["label"].nunique() != 2:
        raise ValueError("Dataset must contain spam and not spam messages.")

    if df["label"].value_counts().min() < 2:
        raise ValueError("At least two messages per category are required.")

    return df


# Train Machine Learning Model
try:

    data = load_data()

    X = data["message"]
    y = data["label"]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y
    )

    # TF-IDF Vectorizer
    vectorizer = TfidfVectorizer()

    X_train_vec = vectorizer.fit_transform(X_train)
    X_test_vec = vectorizer.transform(X_test)

    # Naive Bayes Algorithm
    model = MultinomialNB()

    model.fit(X_train_vec, y_train)

    # Model Accuracy
    y_pred = model.predict(X_test_vec)

    accuracy = accuracy_score(y_test, y_pred) * 100

except Exception as e:

    st.error(f"Error: {e}")
    st.stop()


# Main Title
st.title("📧 Email Spam Detection System")

st.write(
    "Machine Learning Based Email Classification System"
)

st.divider()


# Dashboard
st.subheader("📊 Project Dashboard")

col1, col2, col3 = st.columns(3)

with col1:
    st.metric(
        "Total Dataset",
        len(data)
    )

with col2:
    st.metric(
        "Spam Messages",
        len(data[data["label"] == "spam"])
    )

with col3:
    st.metric(
        "Not Spam Messages",
        len(data[data["label"] == "not spam"])
    )

st.divider()

# Accuracy Display
st.subheader("🎯 Model Performance")

st.metric(
    "Model Accuracy",
    f"{accuracy:.2f}%"
)

st.progress(int(round(accuracy)))

st.divider()


# Email Input
st.subheader("📩 Check Your Email")

st.write(
    "Enter your email message below to check whether "
    "it is Spam or Not Spam."
)

message = st.text_area(
    "Enter Email Message",
    placeholder="Type your email message here...",
    height=180
)


# Detection Button
if st.button("Detect Spam"):

    if message.strip() == "":

        st.warning("Please enter an email message.")

    else:

        message_vec = vectorizer.transform([message])

        result = model.predict(message_vec)[0]

        probabilities = model.predict_proba(message_vec)[0]

        confidence = probabilities[
            list(model.classes_).index(result)
        ] * 100

        st.divider()

        if result == "spam":

            st.error("This Email is SPAM!")

        else:

            st.success("This Email is NOT SPAM!")

        st.metric(
            "Prediction Confidence",
            f"{confidence:.2f}%"
        )