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