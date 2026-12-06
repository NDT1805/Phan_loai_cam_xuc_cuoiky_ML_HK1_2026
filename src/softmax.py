import numpy as np
from scipy import sparse


class SoftmaxTuViet:
    """Softmax Regression (Logistic Regression nhiều lớp) tự viết: mini-batch gradient descent, momentum, L2 regularization."""

    def __init__(self, lr=1.0, so_vong=20, co_lo=64, momentum=0.9, l2=1e-5,
                 trong_so_lop=None, random_state=42):
        if trong_so_lop not in (None, "can_bang"):
            raise ValueError(f"trong_so_lop phải là None hoặc 'can_bang', không phải {trong_so_lop!r}")
        self.lr = lr                       # learning rate: mỗi bước đi xa bao nhiêu
        self.so_vong = so_vong             # số epoch (mỗi epoch duyệt hết train một lần)
        self.co_lo = co_lo                 # kích thước mini-batch (số câu mỗi lô)
        self.momentum = momentum           # momentum: giữ lại bao nhiêu phần hướng đi cũ
        self.l2 = l2                       # hệ số L2 regularization (phạt trọng số lớn)
        self.trong_so_lop = trong_so_lop   # class weight: None = mọi câu như nhau; "can_bang" = lớp nhỏ nặng hơn (cost-sensitive)
        self.random_state = random_state   # random_state: cố định cách shuffle dữ liệu mỗi epoch

    @staticmethod
    def softmax(Z):
        """Đổi điểm thành xác suất: e^z chia tổng e^z của cùng hàng."""
        Z = Z - Z.max(axis=1, keepdims=True)    # trừ giá trị lớn nhất để exp không tràn số
        E = np.exp(Z)
        return E / E.sum(axis=1, keepdims=True)

    def _loss_va_gradient(self, X, y_so, s):
        """Loss = cross-entropy trung bình (có class weight) + 0.5*l2*||W||^2; trả về loss và gradient theo W, b."""
        n = X.shape[0]
        P = self.softmax(np.asarray(X @ self.W_) + self.b_)   # (n, K) xác suất
        p_dung = P[np.arange(n), y_so]                         # xác suất mô hình gán cho nhãn đúng
        ty_trong = s / s.sum()
        loss = np.sum(ty_trong * -np.log(p_dung)) + 0.5 * self.l2 * np.sum(self.W_ ** 2)
        G = P.copy()
        G[np.arange(n), y_so] -= 1                             # P - Y (Y: nhãn dạng one-hot)
        G *= ty_trong[:, None]
        gW = np.asarray(X.T @ G) + self.l2 * self.W_
        gb = G.sum(axis=0)
        return loss, gW, gb

    def _trong_so_cau(self, y_so):
        """Class weight của từng câu: "can_bang" -> câu lớp c nặng n / (số lớp * số câu lớp c), như class_weight="balanced"; None -> 1."""
        n, so_lop = len(y_so), len(self.classes_)
        if self.trong_so_lop == "can_bang":
            return (n / (so_lop * np.bincount(y_so, minlength=so_lop)))[y_so]
        return np.ones(n)

    def tinh_loss(self, X, y):
        """Loss trên (X, y) với W_, b_ hiện tại (dùng để so với nghiệm của thư viện)."""
        y_so = np.searchsorted(self.classes_, np.asarray(y))
        return self._loss_va_gradient(sparse.csr_matrix(X), y_so, self._trong_so_cau(y_so))[0]

    def fit(self, X, y):
        X = sparse.csr_matrix(X)
        y = np.asarray(y)
        self.classes_ = np.unique(y)
        y_so = np.searchsorted(self.classes_, y)              # nhãn -> chỉ số 0, 1, 2...
        n, so_tu = X.shape
        so_lop = len(self.classes_)

        s = self._trong_so_cau(y_so)

        rng = np.random.default_rng(self.random_state)
        self.W_ = np.zeros((so_tu, so_lop))                    # trọng số: mỗi từ một hàng, mỗi lớp một cột
        self.b_ = np.zeros(so_lop)                             # bias của mỗi lớp
        vW, vb = np.zeros_like(self.W_), np.zeros_like(self.b_)
        self.lich_su_loss_ = [self._loss_va_gradient(X, y_so, s)[0]]   # loss trước khi học

        for _ in range(self.so_vong):
            thu_tu = rng.permutation(n)                         # shuffle thứ tự câu đầu mỗi epoch
            for bat_dau in range(0, n, self.co_lo):
                lo = thu_tu[bat_dau:bat_dau + self.co_lo]
                _, gW, gb = self._loss_va_gradient(X[lo], y_so[lo], s[lo])
                vW = self.momentum * vW - self.lr * gW          # momentum: cộng dồn hướng đi cũ
                vb = self.momentum * vb - self.lr * gb
                self.W_ += vW
                self.b_ += vb
            self.lich_su_loss_.append(self._loss_va_gradient(X, y_so, s)[0])   # loss trên train sau mỗi epoch
        return self

    def diem(self, X):
        """Điểm của từng lớp: z = X·W + b."""
        return np.asarray(sparse.csr_matrix(X) @ self.W_) + self.b_

    def predict_proba(self, X):
        return self.softmax(self.diem(X))

    def predict(self, X):
        return self.classes_[np.argmax(self.diem(X), axis=1)]