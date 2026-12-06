import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score


def danh_gia(y_that, y_doan, ten_lop):
    """Trả về accuracy, macro-F1 và F1 từng lớp (ten_lop: dict mã -> tên)."""
    ma_lop = list(ten_lop.keys())
    f1_tung_lop = f1_score(y_that, y_doan, labels=ma_lop, average=None, zero_division=0)
    ket_qua = {"accuracy": float(accuracy_score(y_that, y_doan)),
               "macro_f1": float(f1_score(y_that, y_doan, labels=ma_lop, average="macro", zero_division=0))}
    for ma, f1 in zip(ma_lop, f1_tung_lop):
        ket_qua[f"F1 {ten_lop[ma]}"] = float(f1)
    return ket_qua


def ma_tran_nham_lan(y_that, y_doan, ten_lop):
    """Bảng nhầm lẫn: hàng = nhãn thật, cột = nhãn mô hình đoán."""
    ma_lop = list(ten_lop.keys())
    ten = list(ten_lop.values())
    bang = confusion_matrix(y_that, y_doan, labels=ma_lop)
    return pd.DataFrame(bang, index=[f"thật: {t}" for t in ten], columns=[f"đoán: {t}" for t in ten])


def ve_ma_tran_nham_lan(cac_ma_tran, tieu_de, duong_dan):
    """Vẽ nhiều ma trận nhầm lẫn cạnh nhau; cac_ma_tran: danh sách (bảng, tên)."""
    # squeeze=False: luôn trả về bảng khung vẽ 2 chiều, kể cả khi chỉ vẽ 1 ma trận
    fig, cac_ax = plt.subplots(1, len(cac_ma_tran), figsize=(6.5 * len(cac_ma_tran), 4.8), squeeze=False)
    for ax, (mt, ten) in zip(cac_ax[0], cac_ma_tran):
        ax.imshow(mt.values, cmap="Blues")
        ax.set_xticks(range(mt.shape[1]), [c.replace("đoán: ", "") for c in mt.columns], rotation=20)
        ax.set_yticks(range(mt.shape[0]), [r.replace("thật: ", "") for r in mt.index])
        ax.set_xlabel("Nhãn mô hình đoán")
        ax.set_ylabel("Nhãn thật")
        nguong = mt.values.max() / 2
        for i in range(mt.shape[0]):
            for j in range(mt.shape[1]):
                ax.text(j, i, mt.iloc[i, j], ha="center", va="center",
                        color="white" if mt.iloc[i, j] > nguong else "black")
        ax.set_title(ten)
    fig.suptitle(tieu_de)
    plt.tight_layout()
    plt.savefig(duong_dan, dpi=150)
    plt.close()


def bootstrap_macro_f1(y_that, cac_du_doan, ten_lop, so_lan=1000, random_state=42):
    """Bootstrap: rút ngẫu nhiên CÓ HOÀN LẠI n câu từ tập chấm rồi tính lại macro-F1; lặp so_lan lần.

    cac_du_doan: dict tên mô hình -> dự đoán. Mọi mô hình dùng CHUNG các lần rút, nên hiệu
    giữa hai mô hình được so trên cùng một bộ câu. Trả về bảng: mỗi cột một mô hình, mỗi hàng một lần rút.
    """
    y_that = np.asarray(y_that)
    cac_du_doan = {ten: np.asarray(d) for ten, d in cac_du_doan.items()}
    ma_lop = list(ten_lop.keys())
    rng = np.random.default_rng(random_state)
    n = len(y_that)
    ket_qua = {ten: [] for ten in cac_du_doan}
    for _ in range(so_lan):
        chon = rng.integers(0, n, size=n)          # n vị trí ngẫu nhiên, được phép trùng nhau
        for ten, y_doan in cac_du_doan.items():
            ket_qua[ten].append(f1_score(y_that[chon], y_doan[chon], labels=ma_lop,
                                         average="macro", zero_division=0))
    return pd.DataFrame(ket_qua)