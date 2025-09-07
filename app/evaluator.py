from transformers import pipeline

emotion_pipeline = pipeline(
    "text-classification",
    model="j-hartmann/emotion-english-distilroberta-base",
    return_all_scores=True
)

sentiment_pipeline = pipeline(
    "text-classification",
    model="jbeno/electra-large-classifier-sentiment",
    return_all_scores=True
)

def analyze_text(text: str):

    emotions = emotion_pipeline(text)[0]
    top_emotions = sorted(emotions, key=lambda x: x['score'], reverse=True)[:3]
    emotion_results = [{"label": emo['label'], "score": emo['score']} for emo in top_emotions]


    sentiment_scores = sentiment_pipeline(text)[0]
    top_sentiment = max(sentiment_scores, key=lambda x: x['score'])
    sentiment_label = {"LABEL_0": "negative", "LABEL_1": "neutral", "LABEL_2": "positive"}.get(top_sentiment['label'], top_sentiment['label'])
    sentiment_result = {"label": sentiment_label, "score": top_sentiment['score']}

    return {"sentiment": sentiment_result, "emotions": emotion_results}
