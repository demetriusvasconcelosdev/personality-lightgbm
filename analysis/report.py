import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn import metrics


def write_report(b, pred, out):
    print(metrics.classification_report(b, pred, zero_division=0))
    metrics.ConfusionMatrixDisplay.from_predictions(b, pred)
    plt.tight_layout()
    plt.savefig(out / "evaluation.png")

    plt.close("all")
