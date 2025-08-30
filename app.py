from flask import Flask , request , jsonify
from flask import Flask, request, jsonify, render_template
import pandas as pd
import spacy
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

nlp = spacy.load("en_core_web_sm")
faq_q = pd.read_csv("faq_data.csv")
questions = faq_q["question"].tolist()
answers = faq_q["answer"].tolist()

def preprocessing(text):
    text = text.lower()
    doc = nlp(text)
    tokens = []
    for token in doc:
        if not token.is_stop and token.is_alpha:
            tokens.append(token.lemma_)
    return " ".join(tokens)

processed_questions = []
for question in questions:
    processed_q = preprocessing(question)
    processed_questions.append(processed_q)
vectorizer = TfidfVectorizer()
tfid_matrix = vectorizer.fit_transform(processed_questions)

def get_answer(user_question):
    user_q = preprocessing(user_question)
    user_v = vectorizer.transform([user_q])
    similarity = cosine_similarity(user_v , tfid_matrix)
    best_match = similarity.argmax()
    return answers[best_match]

app = Flask(__name__)

@app.route("/get_answer", methods=["GET"])
def answer_api():
    question = request.args.get("question", "")
    ans = get_answer(question)
    return jsonify({"answer": ans})

@app.route("/")
def home():
    return render_template("index.html")

if __name__ == "__main__":
    app.run(debug=True)

