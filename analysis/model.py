from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import make_column_transformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn import metrics

from lightgbm import LGBMClassifier as Model


def fit_and_predict(x, y):

    train, test, a, b = train_test_split(
        x, y, test_size=0.2, random_state=42, stratify=y
    )
    numbers = x.select_dtypes(include="number").columns.tolist()
    categories = x.columns.difference(numbers).tolist()
    prep = make_column_transformer(
        (make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), numbers),
        (OneHotEncoder(handle_unknown="ignore", sparse_output=False), categories),
    )
    model = make_pipeline(prep, Model(random_state=42, verbosity=-1, n_jobs=2))
    model.fit(train, a)
    pred = model.predict(test)

    return b, pred
