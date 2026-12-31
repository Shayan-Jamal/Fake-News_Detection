import streamlit as st
import joblib
import models


lr = joblib.load("models/logistic_model.pkl")
nb = joblib.load("models/naive_bayes_model.pkl")
svm = joblib.load("models/svm_model.pkl")

vectorizer = joblib.load("models/tfidf_vectorizer.pkl")
vectorizer = joblib.load("models/tfidf_vectorizer.pkl")

st.title("Fake News Detection System")

st.write(
    "Enter a news article to analyse its classification."
)

news = st.text_area("Enter your news article here: ")
if st.button("Analyse news"):
    if news.strip():
        vector = vectorizer.transform([news])
        lr_results = lr.predict(vector)
        nb_results = lr.predict(vector)
        svm_results = lr.predict(vector)

        coll1,coll2,coll3= st.columns(3)

        with coll1:
            st.subheader("Logistic Regression")
            if lr_results == 1:
                st.success("Prediction: Real News")
            else:
                st.error("Prediction: False News")
        with coll2:
            st.subheader("Naive Bayes")
            if nb_results == 1:
                st.success("Prediction: Real News")
            else:
                st.error("Prediction: False News")
        with coll3:
            st.subheader("Linear SVM")
            if svm_results == 1:
                st.success("Prediction: Real News")
            else:
                st.error("Prediction: False News")
        if svm_results + lr_results + nb_results >= 2:
            st.success("News is predicted as Real")
        else:
            st.error("News is predicted as False")
    else:
        st.warning("Please enter a news article.")