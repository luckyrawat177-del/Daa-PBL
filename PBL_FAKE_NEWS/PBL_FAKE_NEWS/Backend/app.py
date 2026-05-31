from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import joblib
from sentence_transformers import SentenceTransformer

xgb_model = joblib.load("xgb_model.joblib")

embedder = SentenceTransformer('all-MiniLM-L6-v2')

class News(BaseModel):
    input: str

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.get("/")
def read_root():
    return {"Hello": "World"}

def analysing(input: str):
    try:
        emb = embedder.encode([input])

        prediction = xgb_model.predict(emb)[0]
        proba = xgb_model.predict_proba(emb)[0]
        confidence = float(max(proba))

        label = "Fake News" if prediction == 0 else "Real News"

        return {
            "prediction": label,
            "confidence": confidence
        }

    except Exception as e:
        return {"error": str(e)}

@app.post("/analyze-news")
def analyze_news(news: News):
    result = analysing(news.input)
    return {
        "input": news.input,
        "result": result
    }

@app.post("/news-url")
def read_news_url(url: News):
    return {"News": "URL is " + url.input}