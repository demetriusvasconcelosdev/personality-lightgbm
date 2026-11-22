import numpy as np
import pandas as pd

targets = ["personality"]


def demo():
    rng = np.random.default_rng(42)
    df = pd.DataFrame(
        rng.normal(size=(600, 29)),
        columns="trait_0 trait_1 trait_2 trait_3 trait_4 trait_5 trait_6 trait_7 trait_8 trait_9 trait_10 trait_11 trait_12 trait_13 trait_14 trait_15 trait_16 trait_17 trait_18 trait_19 trait_20 trait_21 trait_22 trait_23 trait_24 trait_25 trait_26 trait_27 trait_28".split(),
    )
    score = df.eval("trait_0+trait_1-trait_2") + rng.normal(0, 0.45, len(df))
    df["personality"] = pd.cut(
        score,
        [-np.inf, -0.7, 0.7, np.inf],
        labels=["introvert", "ambivert", "extrovert"],
    )
    return df


def load(path=None):
    df = pd.read_csv(path) if path else demo()
    df = df.dropna(subset=targets).drop_duplicates()
    x = df.drop(columns=targets)
    y = df[targets] if len(targets) > 1 else df[targets[0]]
    return x, y
