import numpy as np
from scipy import sparse


class NaiveBayesTuViet:
    """Naive Bayes đa thức (Multinomial) tự viết bằng NumPy, làm mượt Laplace."""

    def __init__(self, alpha=1.0, prior="du_lieu"):
        if prior not in ("du_lieu", "deu"):
            raise ValueError(f"prior phải là 'du_lieu' hoặc 'deu', không phải {prior!r}")
        self.alpha = alpha      # hệ số làm mượt Laplace
        self.prior = prior      # "du_lieu": P(c) theo tỷ lệ train; "deu": mọi lớp như nhau

    def fit(self, X, y):
        X = sparse.csr_matrix(X)
        y = np.asarray(y)
        self.classes_ = np.unique(y)
        so_lop, so_tu = len(self.classes_), X.shape[1]

        self.dem_tu_ = np.zeros((so_lop, so_tu))     # số lần mỗi từ xuất hiện trong mỗi lớp
        self.log_prior_ = np.zeros(so_lop)           # log P(c)
        for j, c in enumerate(self.classes_):
            X_lop = X[y == c]
            self.dem_tu_[j] = np.asarray(X_lop.sum(axis=0)).ravel()
            if self.prior == "du_lieu":
                self.log_prior_[j] = np.log(X_lop.shape[0] / X.shape[0])
            else:
                self.log_prior_[j] = np.log(1.0 / so_lop)

        # P(từ | lớp) = (số lần từ trong lớp + alpha) / (tổng số từ của lớp + alpha * số từ vựng)
        tu_so = self.dem_tu_ + self.alpha
        mau_so = self.dem_tu_.sum(axis=1, keepdims=True) + self.alpha * so_tu
        self.log_likelihood_ = np.log(tu_so / mau_so)
        return self

    def diem_log(self, X):
        """log P(c) + tổng log P(từ | c) cho từng câu và từng lớp."""
        return sparse.csr_matrix(X) @ self.log_likelihood_.T + self.log_prior_

    def predict_proba(self, X):
        diem = self.diem_log(X)
        diem = diem - diem.max(axis=1, keepdims=True)   # trừ giá trị lớn nhất để exp không tràn số
        xac_suat = np.exp(diem)
        return xac_suat / xac_suat.sum(axis=1, keepdims=True)

    def predict(self, X):
        return self.classes_[np.argmax(self.diem_log(X), axis=1)]