import re
import numpy as np
import joblib
from fastapi import FastAPI
from pydantic import BaseModel
from scipy.sparse import hstack

app=FastAPI()

model=joblib.load("model.joblib")
vectorizer=joblib.load("vectorizer.joblib")
scaler=joblib.load("scaler.joblib")

class EmailRequest(BaseModel):
    text:str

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

@app.post("/predict")
def predict_email(data:EmailRequest):
    cleaned=clean_text(data.text)
    tfidf=vectorizer.transform([cleaned])
    extra=np.array([extract_features(data.text)])
    extra_scaled=scaler.transform(extra)
    final_input=hstack([tfidf,extra_scaled])

    prediction=model.predict(final_input)[0]
    probability=model.predict_proba(final_input)[0][1]

    if probability>0.8:
        risk="High"
    elif probability>0.5:
        risk="Medium"
    else:
        risk="Low"

    feature_values=extract_features(data.text)

    feature_analysis={
        "link_count":feature_values[0],
        "exclamation_count":feature_values[1],
        "uppercase_ratio":round(feature_values[2],3),
        "digit_ratio":round(feature_values[3],3),
        "email_length":feature_values[4],
        "suspicious_word_count":feature_values[5]
    }

    return {
        "prediction":"Spam" if prediction==1 else "Not Spam",
        "probability":round(float(probability),4),
        "risk_level":risk,
        "feature_analysis":feature_analysis
    }
