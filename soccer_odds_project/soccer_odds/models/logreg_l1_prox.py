import numpy as np

def sigmoid(z):
    z = np.clip(z, -35, 35)  # numeric stability
    return 1.0 / (1.0 + np.exp(-z))

def soft_threshold(w, thresh):
    return np.sign(w) * np.maximum(np.abs(w) - thresh, 0.0)

def logloss_binary(y, p, eps=1e-15):
    p = np.clip(p, eps, 1 - eps)
    return -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))

def fit_logreg_l1_prox(X, y, lam=1e-2, lr=0.5, n_iter=2000, fit_intercept=True, verbose=False):
    """
    Proximal gradient descent for L1-regularized logistic regression.

    Objective:
      (1/n) * sum log(1+exp(-y_i * (b + x_i^T w))) + lam * ||w||_1
    Here y is in {0,1}. We use standard logistic loss form.
    """
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)
    n, d = X.shape

    w = np.zeros(d, dtype=float)
    b = 0.0

    for it in range(n_iter):
        # predictions
        z = X @ w + (b if fit_intercept else 0.0)
        p = sigmoid(z)

        # gradients of average logloss
        grad_w = (X.T @ (p - y)) / n
        if fit_intercept:
            grad_b = np.mean(p - y)
            b = b - lr * grad_b

        # proximal step on w
        w = soft_threshold(w - lr * grad_w, lr * lam)

        if verbose and (it % 200 == 0 or it == n_iter - 1):
            loss = logloss_binary(y, sigmoid(X @ w + (b if fit_intercept else 0.0))) + lam * np.sum(np.abs(w))
            print(f"iter={it:4d} loss={loss:.6f}")

    return {"w": w, "b": b}

def predict_proba(model, X):
    X = np.asarray(X, dtype=float)
    return sigmoid(X @ model["w"] + model["b"])
