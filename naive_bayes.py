import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix,classification_report
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
data = {
   "text": [
       "win a free prize now",
       "free offer just for you",
       "claim your free gift today",
       "limited offer buy now",
       "congratulations you won cash prize",
       "get cheap loans fast",
       "free entry win cash now",
       "exclusive offer click here",
       "earn money fast free",
       "urgent offer claim your prize",
       # ham
       "meeting at 10 am tomorrow",
       "please review the project report",
       "lunch with the team today",
       "can we reschedule the call",
       "see attached notes from class",
       "happy birthday have a great day",
       "dinner at home tonight",
       "assignment due on friday",
       "thanks for your help yesterday",
       "schedule the project meeting",
   ],
   "label": ["spam"] * 10 + ["ham"] * 10,
}
df = pd.DataFrame(data)
print(df.shape)
df.head(20)

x_train, x_test, y_train, y_test = train_test_split(
    df["text"], df["label"], test_size=0.2
)
vectorizer=CountVectorizer()
x_train_vec=vectorizer.fit_transform(x_train)
x_test_vec=vectorizer.fit_transform(x_test)
print("vocabulary size:\n",len(vectorizer.vocabulary_))
model=MultinomialNB(alpha=0.1)
model.fit(x_train_vec,y_train)
print("Model is successfully trained.")
