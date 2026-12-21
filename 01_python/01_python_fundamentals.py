"""Python foundations: variables, control flow, collections, functions, files."""
from pathlib import Path
from collections import Counter

age, score, name = 24, 87.5, "Arafat"
print(type(age), type(score), type(name))
grade = "A" if score >= 80 else "B" if score >= 70 else "Needs improvement"
print(f"{name}: {grade}")
print([n*n for n in range(1, 6)])
features = {"age": age, "score": score, "passed": True}
features["department"] = "Data Science"
print(features)

def calculate_mean(values: list[float]) -> float:
    if not values:
        raise ValueError("values must not be empty")
    return sum(values) / len(values)

raw = ["10", "20", "not-a-number", "40"]
parsed = []
for value in raw:
    try:
        parsed.append(float(value))
    except ValueError:
        print("Skipping invalid value:", value)
print("Mean:", calculate_mean(parsed))
out = Path("outputs")
out.mkdir(exist_ok=True)
(out / "hello.txt").write_text("Data Science starts with Python.\n", encoding="utf-8")
print(Counter(["cat", "dog", "cat", "bird", "dog", "cat"]))
