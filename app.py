# Lancer : streamlit run app.py   (app.py et le CSV dans le même dossier)
# Même préparation et même modèle que dans le notebook.
from pathlib import Path
import numpy as np, pandas as pd, streamlit as st
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Lasso
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler, FunctionTransformer

df = pd.read_csv(Path(__file__).with_name("student_habits_performance.csv"),
                 keep_default_na=False, na_values=[""])
X = df.drop(columns=["student_id", "exam_score"])
y = df["exam_score"]
num = X.select_dtypes("number").columns.tolist()
cat = [c for c in X.columns if c not in num]

def add_features(X):
    X = X.copy()
    X["ecrans_total"] = X.social_media_hours + X.netflix_hours
    X["ratio_etude_ecrans"] = X.study_hours_per_day / (1 + X.ecrans_total)
    X["etude_x_presence"] = X.study_hours_per_day * X.attendance_percentage / 100
    return X

new = ["ecrans_total", "ratio_etude_ecrans", "etude_x_presence"]
ordinal = {"diet_quality": ["Poor","Fair","Good"],
           "parental_education_level": ["None","High School","Bachelor","Master"],
           "internet_quality": ["Poor","Average","Good"]}
nominal = [c for c in cat if c not in ordinal]

prep = ColumnTransformer([
    ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), num + new),
    ("ord", Pipeline([("imp", SimpleImputer(strategy="most_frequent")),
                      ("enc", OrdinalEncoder(categories=list(ordinal.values()))), ("sc", StandardScaler())]), list(ordinal)),
    ("nom", Pipeline([("imp", SimpleImputer(strategy="most_frequent")),
                      ("enc", OneHotEncoder(drop="if_binary", handle_unknown="ignore"))]), nominal),
])
def make(model):
    return Pipeline([("fe", FunctionTransformer(add_features)), ("prep", clone(prep)), ("model", model)])

@st.cache_resource
def train():
    X_train, _, y_train, _ = train_test_split(X, y, test_size=0.2, random_state=42)
    return make(Lasso(alpha=0.1, max_iter=20000)).fit(X_train, y_train)

def predict(data):
    return np.clip(train().predict(data), 0, 100)

st.title("Prédire la note d'examen")
st.caption("Modèle Lasso entraîné sur des données simulées : résultat indicatif.")
row = {}
for c in X.columns:
    if c in num:
        cast = int if X[c].dtype.kind == "i" else float
        row[c] = st.slider(c, cast(X[c].min()), cast(X[c].max()), cast(X[c].median()))
    else:
        row[c] = st.selectbox(c, sorted(X[c].unique()))
st.metric("Note prédite", f"{predict(pd.DataFrame([row]))[0]:.1f} / 100")
