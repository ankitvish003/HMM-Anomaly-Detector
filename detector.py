"""Train on normal data, flag points with very low likelihood."""
import numpy as np

from hmm import GaussianHMM


def make_signal(n=1000, anomalies=0, seed=0):
    """Synthetic sensor signal that switches between 3 normal modes."""
    rng = np.random.default_rng(seed)
    A = [[.96, .02, .02], [.02, .96, .02], [.02, .02, .96]]
    s, states = 0, []
    for _ in range(n):
        s = rng.choice(3, p=A[s])
        states.append(s)
    x = rng.normal(np.array([10, 20, 30])[states], 1.5)
    y = np.zeros(n, dtype=bool)
    idx = rng.choice(n, anomalies, replace=False)
    x[idx] += rng.choice([-1, 1], anomalies) * rng.uniform(12, 25, anomalies)
    y[idx] = True
    return x, y


def detect(model, train_x, x, percentile=1.0):
    threshold = np.percentile(model.log_likelihoods(train_x), percentile)
    scores = model.log_likelihoods(x)
    return scores, threshold, scores < threshold


if __name__ == "__main__":
    train_x, _ = make_signal(2000, seed=1)
    test_x, truth = make_signal(1000, anomalies=30, seed=2)
    model = GaussianHMM().fit(train_x)
    _, _, flag = detect(model, train_x, test_x)
    tp = (flag & truth).sum()
    precision, recall = tp / max(flag.sum(), 1), tp / truth.sum()
    print(f"Precision: {precision:.3f}  Recall: {recall:.3f}  "
          f"F1: {2 * precision * recall / (precision + recall + 1e-9):.3f}")
