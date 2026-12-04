from __future__ import annotations

import math
from statistics import NormalDist

import numpy as np


def _logsumexp(values: np.ndarray) -> float:
    maximum = float(np.max(values))
    return maximum + math.log(float(np.exp(values - maximum).sum()))


def binomial_cdf(k: int, n: int, p: float) -> float:
    if k < 0:
        return 0.0
    if k >= n:
        return 1.0
    if p <= 0.0:
        return 1.0
    if p >= 1.0:
        return 0.0
    i = np.arange(k + 1, dtype=int)
    logs = np.array(
        [
            math.lgamma(n + 1)
            - math.lgamma(int(j) + 1)
            - math.lgamma(n - int(j) + 1)
            + int(j) * math.log(p)
            + (n - int(j)) * math.log1p(-p)
            for j in i
        ]
    )
    return min(1.0, math.exp(_logsumexp(logs)))


def clopper_pearson_upper(k: int, n: int, alpha: float) -> float:
    if n <= 0:
        return 1.0
    if k >= n:
        return 1.0
    low, high = 0.0, 1.0
    for _ in range(70):
        mid = (low + high) / 2.0
        if binomial_cdf(k, n, mid) > alpha:
            low = mid
        else:
            high = mid
    return (low + high) / 2.0


def clopper_pearson_lower(k: int, n: int, alpha: float) -> float:
    if n <= 0 or k <= 0:
        return 0.0
    if k >= n:
        return alpha ** (1.0 / n)
    low, high = 0.0, 1.0
    for _ in range(70):
        mid = (low + high) / 2.0
        upper_tail = 1.0 - binomial_cdf(k - 1, n, mid)
        if upper_tail < alpha:
            low = mid
        else:
            high = mid
    return (low + high) / 2.0


def auc_score(y: np.ndarray, score: np.ndarray) -> float:
    y = np.asarray(y, dtype=int)
    score = np.asarray(score, dtype=float)
    positive = y == 1
    n_pos = int(positive.sum())
    n_neg = len(y) - n_pos
    if n_pos == 0 or n_neg == 0:
        return 0.5
    order = np.argsort(score, kind="mergesort")
    sorted_scores = score[order]
    ranks = np.empty(len(score), dtype=float)
    start = 0
    while start < len(score):
        end = start + 1
        while end < len(score) and sorted_scores[end] == sorted_scores[start]:
            end += 1
        average_rank = 0.5 * (start + 1 + end)
        ranks[order[start:end]] = average_rank
        start = end
    rank_sum = float(ranks[positive].sum())
    return (rank_sum - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)


def fit_logistic(
    x: np.ndarray,
    y: np.ndarray,
    *,
    steps: int = 800,
    learning_rate: float = 0.03,
    l2: float = 1e-3,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    mean = x.mean(axis=0)
    scale = x.std(axis=0)
    scale[scale < 1e-8] = 1.0
    z = (x - mean) / scale
    z = np.column_stack([np.ones(len(z)), z])
    weights = np.zeros(z.shape[1], dtype=float)
    m = np.zeros_like(weights)
    v = np.zeros_like(weights)
    for step in range(1, steps + 1):
        logits = np.clip(z @ weights, -30.0, 30.0)
        probabilities = 1.0 / (1.0 + np.exp(-logits))
        gradient = z.T @ (probabilities - y) / len(y)
        gradient[1:] += l2 * weights[1:]
        m = 0.9 * m + 0.1 * gradient
        v = 0.999 * v + 0.001 * gradient**2
        m_hat = m / (1.0 - 0.9**step)
        v_hat = v / (1.0 - 0.999**step)
        weights -= learning_rate * m_hat / (np.sqrt(v_hat) + 1e-8)
    return weights, mean, scale


def predict_logistic(model: tuple[np.ndarray, np.ndarray, np.ndarray], x: np.ndarray) -> np.ndarray:
    weights, mean, scale = model
    z = (np.asarray(x, dtype=float) - mean) / scale
    z = np.column_stack([np.ones(len(z)), z])
    logits = np.clip(z @ weights, -30.0, 30.0)
    return 1.0 / (1.0 + np.exp(-logits))


def normal_quantile(probability: float) -> float:
    return NormalDist().inv_cdf(probability)

