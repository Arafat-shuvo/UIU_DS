"""K-Means customer segmentation and cluster profiling."""
import numpy as np,pandas as pd,matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
rng=np.random.default_rng(42); n=900; seg=rng.choice(3,n,p=[.35,.4,.25])
centers=np.array([[250,3,25,6],[900,9,60,24],[1800,15,110,48]])
scales=np.array([[90,1.5,8,3],[180,2,12,6],[300,3,18,10]])
values=np.vstack([rng.normal(centers[s],scales[s]) for s in seg])
cols=["annual_spend","visits_per_month","basket_value","loyalty_months"]
df=pd.DataFrame(values,columns=cols).clip(lower=0); Z=StandardScaler().fit_transform(df)
for k in range(2,7):
 m=KMeans(n_clusters=k,n_init=20,random_state=42); labels=m.fit_predict(Z)
 print(k,"inertia",m.inertia_,"silhouette",silhouette_score(Z,labels))
df["cluster"]=KMeans(n_clusters=3,n_init=20,random_state=42).fit_predict(Z)
print(df.groupby("cluster")[cols].median().round(1)); df.to_csv("customer_segments.csv",index=False)
for c,g in df.groupby("cluster"): plt.scatter(g.annual_spend,g.visits_per_month,label=f"Cluster {c}",alpha=.6)
plt.xlabel("Annual spend"); plt.ylabel("Visits/month"); plt.legend(); plt.tight_layout(); plt.savefig("customer_segments.png",dpi=160)
