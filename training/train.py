import re
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.metrics import classification_report,f1_score
from sklearn.preprocessing import StandardScaler
from scipy.sparse import hstack
import joblib
import os

os.makedirs("../backend",exist_ok=True)

DATA_PATH="combined_data.csv"

def clean_text(text):
    text=str(text).lower()
    text=re.sub(r"http\S+"," ",text)
    text=re.sub(r"\d+"," ",text)
    text=re.sub(r"[^a-zA-Z\s]"," ",text)
    text=re.sub(r"\s+"," ",text).strip()
    return text

def extract_features(text):
    link_count=len(re.findall(r"http\S+",text))
    exclamation_count=text.count("!")
    uppercase_ratio=sum(1 for c in text if c.isupper())/max(len(text),1)
    digit_ratio=sum(1 for c in text if c.isdigit())/max(len(text),1)
    length=len(text)
    suspicious_words=["free","win","money","offer","urgent","limited","click","buy","cash"]
    suspicious_count=sum(text.lower().count(w) for w in suspicious_words)
    return [link_count,exclamation_count,uppercase_ratio,digit_ratio,length,suspicious_count]

df=pd.read_csv(DATA_PATH)
df=df.dropna()

df["clean"]=df["text"].apply(clean_text)

X_train,X_test,y_train,y_test=train_test_split(
    df["clean"],df["label"],
    test_size=0.2,
    random_state=42,
    stratify=df["label"]
)

vectorizer=TfidfVectorizer(ngram_range=(1,2),max_features=15000)
X_train_tfidf=vectorizer.fit_transform(X_train)
X_test_tfidf=vectorizer.transform(X_test)

train_features=np.array([extract_features(t) for t in X_train])
test_features=np.array([extract_features(t) for t in X_test])

scaler=StandardScaler()
train_features=scaler.fit_transform(train_features)
test_features=scaler.transform(test_features)

X_train_final=hstack([X_train_tfidf,train_features])
X_test_final=hstack([X_test_tfidf,test_features])

models={
    "Logistic":LogisticRegression(max_iter=1000,class_weight="balanced"),
    "RandomForest":RandomForestClassifier(n_estimators=200,class_weight="balanced"),
    "XGBoost":XGBClassifier(eval_metric="logloss")
}

best_model=None
best_score=0

for name,model in models.items():
    model.fit(X_train_final,y_train)
    preds=model.predict(X_test_final)
    score=f1_score(y_test,preds)
    print(name,"F1:",score)
    if score>best_score:
        best_score=score
        best_model=model

print("\nBest Model:",best_model)
print(classification_report(y_test,best_model.predict(X_test_final)))

joblib.dump(best_model,"../backend/model.joblib")
joblib.dump(vectorizer,"../backend/vectorizer.joblib")
joblib.dump(scaler,"../backend/scaler.joblib")
