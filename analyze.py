from pathlib import Path
import sys
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

rng = np.random.default_rng(42)
out = Path("output")
out.mkdir(exist_ok=True)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import make_column_transformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn import metrics
from dataset import load
from lightgbm import LGBMClassifier as Model

x, y = load(*sys.argv[1:])
x.describe(include="all").to_csv(out / "summary.csv")
train, test, a, b = train_test_split(x, y, test_size=0.2, random_state=42, stratify=y)
numbers = x.select_dtypes(include="number").columns.tolist()
categories = x.columns.difference(numbers).tolist()
prep = make_column_transformer(
    (make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), numbers),
    (OneHotEncoder(handle_unknown="ignore", sparse_output=False), categories),
)
model = make_pipeline(prep, Model(random_state=42, verbosity=-1, n_jobs=2))
model.fit(train, a)
pred = model.predict(test)
print(metrics.classification_report(b, pred, zero_division=0))
metrics.ConfusionMatrixDisplay.from_predictions(b, pred)
plt.tight_layout()
plt.savefig(out / "evaluation.png")
