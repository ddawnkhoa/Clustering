"""Secondary Wine sensitivity analysis, separate from the primary benchmark."""
from src.benchmark import OUT, save
from src.data import load_dataset
from src.model import DenMune
from src.metrics import evaluate
import csv
from sklearn.manifold import TSNE
from sklearn.preprocessing import StandardScaler


def run():
    """Keep K selected at seed 42 fixed across five alternative embeddings."""
    X,y = load_dataset("wine")
    with (OUT/"wine_best.csv").open() as f:
        k = int(next(csv.DictReader(f))["k"])
    rows = []
    for seed in range(5):
        coords = TSNE(init="random", random_state=seed, learning_rate="auto",
                      perplexity=30).fit_transform(StandardScaler().fit_transform(X))
        model = DenMune(k).fit(coords)
        rows.append(dict(seed=seed, k=k, clusters=model.n_clusters_, **evaluate(y,model.labels_)))
    save("wine_seeds", rows)


if __name__ == "__main__":
    run()
