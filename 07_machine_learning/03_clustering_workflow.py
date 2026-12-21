"""K-Means: scaling, inertia, silhouette, and cluster profiling."""
import pandas as pd
from sklearn.datasets import make_blobs
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
X,_=make_blobs(n_samples=600,centers=4,cluster_std=1.2,random_state=42)
df=pd.DataFrame(X,columns=["feature_1","feature_2"]); Z=StandardScaler().fit_transform(df)
for k in range(2,8):
 m=KMeans(n_clusters=k,n_init=20,random_state=42); labels=m.fit_predict(Z)
 print(k,"inertia",m.inertia_,"silhouette",silhouette_score(Z,labels))
df["cluster"]=KMeans(n_clusters=4,n_init=20,random_state=42).fit_predict(Z)
print(df.groupby("cluster").agg(["mean","std","count"]))
