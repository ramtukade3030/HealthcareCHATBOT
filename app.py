import re
from difflib import get_close_matches

import pandas as pd
import streamlit as st
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.naive_bayes import BernoulliNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

# Everyday words -> names used in the dataset
SYNONYMS = {
    "fever": "high fever",
    "temperature": "high fever",
    "tired": "fatigue",
    "tiredness": "fatigue",
    "stomach ache": "stomach pain",
    "loose motion": "diarrhoea",
    "diarrhea": "diarrhoea",
    "sneezing": "continuous sneezing",
    "vomit": "vomiting",
    "head ache": "headache",
    "body pain": "muscle pain",
    "sore throat": "throat irritation",
}


def clean(text):
    """Lowercase, and turn underscores and extra spaces into one space."""
    return " ".join(str(text).lower().replace("_", " ").split())


@st.cache_resource
def build_model():
    data = pd.read_csv("Training.csv")
    data = data.loc[:, ~data.columns.str.startswith("Unnamed")]
    data = data.dropna().drop_duplicates()

    X = data.drop(columns="prognosis")
    y = data["prognosis"].str.strip()
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    search = GridSearchCV(
        RandomForestClassifier(n_estimators=100, criterion="entropy", random_state=42),
        {"max_depth": [None, 10, 20]},
        cv=3,
    )
    search.fit(X_train, y_train)
    model = search.best_estimator_

    scores = {"Random Forest": model.score(X_test, y_test)}
    others = {
        "Naive Bayes": BernoulliNB(),
        "SVM": SVC(),
        "KNN": KNeighborsClassifier(),
        "Decision Tree": DecisionTreeClassifier(random_state=42),
    }
    for name, other in others.items():
        scores[name] = other.fit(X_train, y_train).score(X_test, y_test)

    return model, list(X.columns), scores


@st.cache_data
def load_info():
    def table(filename):
        rows = pd.read_csv(filename, header=None).fillna("")
        return {clean(r[0]): list(r[1:]) for r in rows.values.tolist()}

    return (
        table("symptom_Description.csv"),
        table("symptom_precaution.csv"),
        table("Symptom-severity.csv"),
    )


def lookup(table, name):
    """Find a disease in a table even if the spelling differs a little between files."""
    key = clean(name)
    if key in table:
        return table[key]
    close = get_close_matches(key, table.keys(), n=1, cutoff=0.8)
    return table[close[0]] if close else None


def find_symptoms(text, features):
    """Match the user's words to dataset symptoms, allowing small typos."""
    lookup = {clean(f): f for f in features}
    for word, real in SYNONYMS.items():
        if real in lookup:
            lookup.setdefault(word, lookup[real])

    found = []
    for part in re.split(r"[,.;\n]|\band\b|\bbut\b", text.lower()):
        words = clean(part).split()
        if not words or {"no", "not", "dont", "don't"} & set(words):
            continue
        i = 0
        while i < len(words):
            # Try the longest phrase first
            for size in range(min(4, len(words) - i), 0, -1):
                phrase = " ".join(words[i:i + size])
                match = get_close_matches(phrase, lookup.keys(), n=1, cutoff=0.85)
                if match:
                    if lookup[match[0]] not in found:
                        found.append(lookup[match[0]])
                    i += size
                    break
            else:
                i += 1
    return found


st.title("Smart Healthcare Chatbot")
st.warning(
    "Student prototype. This is not a medical diagnosis. "
    "For chest pain, breathing trouble or fainting, call 108 or 112."
)

model, features, scores = build_model()
descriptions, precautions, severity = load_info()

with st.sidebar:
    st.header("Model accuracy (test set)")
    for name, score in scores.items():
        st.write(f"{name}: {score:.1%}")

days = st.number_input("For how many days?", min_value=1, max_value=60, value=1)
message = st.chat_input("Example: fever, headache, cough")

if message:
    st.chat_message("user").write(message)
    found = find_symptoms(message, features)

    with st.chat_message("assistant"):
        if found:
            st.write("I understood: " + ", ".join(clean(s) for s in found))

        if len(found) < 2:
            st.write("Please type at least 2 symptoms in one message, separated by commas.")
        else:
            row = pd.DataFrame([[int(f in found) for f in features]], columns=features)
            chances = model.predict_proba(row)[0]
            order = chances.argsort()[::-1][:3]
            disease = model.classes_[order[0]]

            st.subheader(f"Most likely: {disease}")
            st.write(f"Share of tree votes: {chances[order[0]]:.0%}")
            if chances[order[0]] < 0.4:
                st.write("The model is not very sure. Add more symptoms for a better result.")
            others = [f"{model.classes_[i]} ({chances[i]:.0%})" for i in order[1:] if chances[i] > 0]
            if others:
                st.write("**Other possibilities:** " + ", ".join(others))

            info = lookup(descriptions, disease)
            if info:
                st.write(info[0])

            tips = [t for t in (lookup(precautions, disease) or []) if t]
            if tips:
                st.write("**Precautions**")
                for tip in tips:
                    st.write(f"- {tip}")

            weights = {k: v[0] for k, v in severity.items()}
            total = sum(float(weights.get(clean(s), 0)) for s in found)
            if total * days / (len(found) + 1) > 13:
                st.error("Severity hint: please see a doctor soon.")
            else:
                st.info("Severity hint: see a doctor if it continues or gets worse.")
