import pandas as pd
import re
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer 
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
import warnings
warnings.filterwarnings('ignore')

# -------- Load Dataset --------
# Load with error handling
try:
    df = pd.read_csv("Restaurant_Reviews.tsv", sep="\t", on_bad_lines='skip')
except:
    # Alternative approach if the above fails
    with open("Restaurant_Reviews_With_Neutral.tsv", 'r', encoding='utf-8') as f:
        lines = f.readlines()
    
    data = []
    for line in lines:
        # Split by the last tab (since only the last column is the label)
        if '\t' in line:
            parts = line.rsplit('\t', 1)
            if len(parts) == 2:
                review = parts[0]
                label = parts[1].strip()
                data.append([review, label])
    
    df = pd.DataFrame(data, columns=['Review', 'Liked'])

# -------- Data Cleaning --------
df = df.dropna()

# Convert to string, remove decimal points, then to float, then to int
df['Liked'] = df['Liked'].astype(str).str.replace(r'\.0$', '', regex=True)
df['Liked'] = pd.to_numeric(df['Liked'], errors='coerce').fillna(0).astype(int)

# -------- Download NLTK resources --------
nltk.download('stopwords', quiet=True)
nltk.download('wordnet', quiet=True)

# -------- Text Preprocessing --------
corpus = []
wordnet_lemmatizer = WordNetLemmatizer()
stop_words = set(stopwords.words('english'))

for review in df['Review']:
    review = re.sub('[^a-zA-Z]', ' ', str(review))
    review = review.lower()
    review = review.split()
    review = [wordnet_lemmatizer.lemmatize(word) for word in review if word not in stop_words]
    review = ' '.join(review)
    corpus.append(review)

# -------- Vectorization --------
cv = CountVectorizer(max_features=1500)
X = cv.fit_transform(corpus).toarray()
y = df['Liked'].values

# -------- Train Model --------
model = MultinomialNB()
model.fit(X, y)

# -------- Sentiment Analysis Function --------
def analyze_sentiment(review_text):
    """
    Analyze sentiment of a restaurant review
    Returns: sentiment label and confidence
    """
    cleaned_review = re.sub('[^a-zA-Z]', ' ', review_text)
    cleaned_review = cleaned_review.lower()
    cleaned_review = cleaned_review.split()
    cleaned_review = [wordnet_lemmatizer.lemmatize(word) for word in cleaned_review if word not in stop_words]
    cleaned_review = ' '.join(cleaned_review)
    
    vector = cv.transform([cleaned_review]).toarray()
    prediction = model.predict(vector)[0]
    probabilities = model.predict_proba(vector)[0]
    confidence = max(probabilities)
    
    if prediction == 0:
        return "Negative", confidence
    elif prediction == 1:
        return "Positive", confidence
    else:
        return "Neutral", confidence

# -------- Main Program --------
def main():
    print("Restaurant Review Sentiment Analyzer")
    print("=" * 40)
    
    while True:
        print("\n" + "-" * 40)
        user_review = input("Enter a restaurant review (or 'quit' to exit): ").strip()
        
        if user_review.lower() == 'quit':
            print("\nThank you for using the Sentiment Analyzer!")
            break
        
        if not user_review:
            print("⚠️ Please enter a valid review!")
            continue
        
        sentiment, confidence = analyze_sentiment(user_review)
        
        print(f"\nResult:")
        print(f"Review: '{user_review[:50]}{'...' if len(user_review) > 50 else ''}'")
        print(f"Sentiment: {sentiment}")
        print(f"Confidence: {confidence:.2%}")
        
        if sentiment == "Positive":
            print("Emoji: 😊")
        elif sentiment == "Negative":
            print("Emoji: 😢")
        else:
            print("Emoji: 😐")

if __name__ == "__main__":
    main()