"""Histogram, scatter, box, and correlation heatmap."""
import numpy as np, pandas as pd, matplotlib.pyplot as plt, seaborn as sns
rng=np.random.default_rng(42)
df=pd.DataFrame({"hours":rng.uniform(0,10,250),"attendance":rng.uniform(.5,1,250)})
df["score"]=35+4.2*df.hours+20*df.attendance+rng.normal(0,7,250)
df["dept"]=rng.choice(["CSE","EEE","BBA"],len(df))
fig,ax=plt.subplots(2,2,figsize=(12,8))
sns.histplot(data=df,x="score",kde=True,ax=ax[0,0])
sns.scatterplot(data=df,x="hours",y="score",hue="dept",ax=ax[0,1])
sns.boxplot(data=df,x="dept",y="score",ax=ax[1,0])
sns.heatmap(df[["hours","attendance","score"]].corr(),annot=True,ax=ax[1,1])
fig.tight_layout(); fig.savefig("data_science_visualization.png",dpi=160); plt.show()
