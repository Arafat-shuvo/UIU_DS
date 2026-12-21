"""Pandas: inspect, clean, group, merge, and reshape."""
import pandas as pd
df = pd.DataFrame({"id":[1,2,3,4,5,5], "dept":["CSE","EEE","CSE","BBA","EEE","EEE"],
 "hours":[5,3,None,7,4,4], "attendance":[.9,.75,.82,.95,None,None], "score":[88,72,80,91,69,69]})
print(df.head()); print(df.info()); print(df.describe(include="all"))
df = df.drop_duplicates("id").copy()
df["hours"] = df.hours.fillna(df.hours.median())
df["attendance"] = df.attendance.fillna(df.attendance.median())
df["passed"] = df.score.ge(70)
print(df.groupby("dept").agg(n=("id","count"), mean_score=("score","mean"),
                             pass_rate=("passed","mean")).reset_index())
departments = pd.DataFrame({"dept":["CSE","EEE","BBA"],"faculty":["Engineering","Engineering","Business"]})
print(df.merge(departments, on="dept", how="left", validate="many_to_one"))
wide = pd.DataFrame({"id":[1,2],"math":[80,90],"statistics":[85,88]})
print(wide.melt(id_vars="id", var_name="course", value_name="mark"))
