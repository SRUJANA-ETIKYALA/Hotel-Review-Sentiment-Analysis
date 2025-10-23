from django.shortcuts import render
from transformers import AutoTokenizer, AutoModelForSequenceClassification, pipeline

# Load RoBERTa model for sentiment
model_name = "cardiffnlp/twitter-roberta-base-sentiment"
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForSequenceClassification.from_pretrained(model_name)

sentiment_pipeline = pipeline("sentiment-analysis", model=model, tokenizer=tokenizer)

def label_to_sentiment(label):
    return {
        "LABEL_0": "Negative",
        "LABEL_1": "Neutral",
        "LABEL_2": "Positive"
    }.get(label, "Unknown")

def home(request):
    sentiment = ""
    review = ""

    if request.method == "POST":
        review = request.POST.get("review")
        result = sentiment_pipeline(review)[0]
        sentiment = label_to_sentiment(result["label"])

    return render(request, 'home.html', {'review': review, 'sentiment': sentiment})
