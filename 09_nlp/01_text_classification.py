"""TF-IDF text classification on a public 20 Newsgroups subset (downloads on first run)."""
from sklearn.datasets import fetch_20newsgroups
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report,confusion_matrix
cats=["rec.sport.baseball","sci.space","comp.graphics"]
d=fetch_20newsgroups(subset="all",categories=cats,remove=("headers","footers","quotes"))
Xt,Xs,yt,ys=train_test_split(d.data,d.target,test_size=.2,stratify=d.target,random_state=42)
model=Pipeline([("tfidf",TfidfVectorizer(ngram_range=(1,2),min_df=2,max_features=50000,sublinear_tf=True)),
 ("classifier",LogisticRegression(max_iter=2000,class_weight="balanced"))]).fit(Xt,yt)
pred=model.predict(Xs); print(classification_report(ys,pred,target_names=d.target_names)); print(confusion_matrix(ys,pred))
print(d.target_names[model.predict(["NASA launched a telescope to observe distant galaxies."])[0]])
