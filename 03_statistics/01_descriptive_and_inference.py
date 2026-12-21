"""Descriptive statistics, confidence intervals, effect size, and hypothesis tests."""
import numpy as np
from scipy import stats
rng = np.random.default_rng(42)
a, b = rng.normal(70, 10, 40), rng.normal(75, 11, 42)
def describe(x):
    return {"n": len(x), "mean": x.mean(), "median": np.median(x),
            "sample_std": x.std(ddof=1), "q1": np.quantile(x,.25), "q3": np.quantile(x,.75)}
print("A:", describe(a), "B:", describe(b))
lo, hi = stats.t.interval(.95, df=len(a)-1, loc=a.mean(), scale=stats.sem(a))
print("95% CI for A mean:", lo, hi)
test = stats.ttest_ind(a, b, equal_var=False)
print("Welch t-test:", test)
pooled = np.sqrt(((len(a)-1)*a.var(ddof=1)+(len(b)-1)*b.var(ddof=1))/(len(a)+len(b)-2))
print("Cohen d:", (b.mean()-a.mean())/pooled)
x = rng.normal(size=100); y = .6*x + rng.normal(scale=.8, size=100)
print("Pearson correlation:", stats.pearsonr(x,y))
