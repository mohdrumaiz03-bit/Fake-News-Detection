import streamlit as st
import joblib
import re
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

nltk.download('stopwords')
nltk.download('wordnet')

model = joblib.load('model.pkl')
vectorizer = joblib.load('vectorizer.pkl')

stopword_set = set(stopwords.words('english'))
ps = WordNetLemmatizer()

def clean_row(row):
    row = row.lower()
    row = re.sub(r'[^a-zA-Z]', ' ', row)
    tokens = row.split()
    tokens = [ps.lemmatize(word) for word in tokens
              if word not in stopword_set]
    return " ".join(tokens)

st.title("Fake and Real News Detection")
st.write("Enter a news article to check whether it is real or fake.")

news = st.text_area("Enter your news here:")

if st.button("Check News"):
    if news.strip():
        cleaned_news = clean_row(news)
        prediction = model.predict(
            vectorizer.transform([cleaned_news])
        )[0]

        if prediction == 0:
            st.success("This is Real News")
        else:
            st.error("This is Fake News")
    else:
        st.warning("Please enter some news.")