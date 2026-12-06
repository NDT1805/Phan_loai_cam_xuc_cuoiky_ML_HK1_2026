from pathlib import Path
import sys
import time
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.exceptions import ConvergenceWarning
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, AdaBoostClassifier
from sklearn.svm import LinearSVC
from sklearn.neural_network import MLPClassifier
from sklearn.utils.class_weight import compute_sample_weight

# Thêm thư mục gốc vào danh sách tìm kiếm để import được src/
GOC = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(GOC))

from src.du_lieu import doc_du_lieu, DATA_PROCESSED, RESULTS, TEN_CAM_XUC, TEN_HANG_MUC
from src.bieu_dien import tao_bo_dem
from src.naive_bayes import NaiveBayesTuViet
from src.softmax import SoftmaxTuViet
from src.danh_gia import danh_gia

# MLP chỉ chạy 20 vòng (bằng Softmax) nên thư viện báo "chưa hội tụ": cố ý -> bỏ qua cảnh báo này   
warnings.filterwarnings("ignore", category=ConvergenceWarning)
pd.set_option("display.width", 200)
pd.set_option("display.max_columns", None)
THU_MUC = RESULTS / "mo_hinh_thu_vien"
THU_MUC.mkdir(parents=True, exist_ok=True)

print("===== PHẦN 5 – BƯỚC 1: BIỂU DIỄN TF-IDF CHO CÁC MÔ HÌNH THƯ VIỆN =====")
train, val, test = doc_du_lieu(DATA_PROCESSED)
bo_tfidf = tao_bo_dem("tfidf")
X_train = bo_tfidf.fit_transform(train["sentence"])   # học từ vựng và IDF CHỈ trên train
X_val = bo_tfidf.transform(val["sentence"])
print(f"X_train: {X_train.shape}, X_val: {X_val.shape}")
cau_rong = X_train.getnnz(axis=1) == 0                # câu không có từ nào trong bộ từ vựng
print("Câu train có vector toàn 0:", train.loc[cau_rong, "sentence"].tolist(),
      "-> hạng mục:", train.loc[cau_rong, "topic"].map(TEN_HANG_MUC).tolist())

print("\n===== PHẦN 5 – BƯỚC 2: kNN VỚI KHOẢNG CÁCH EUCLID SO VỚI COSINE =====")
# Vector toàn 0 cách MỌI câu đúng 1 đơn vị (Euclid) -> thành láng giềng của câu không có câu nào thật gần
for metric in ["euclidean", "cosine"]:
    knn = KNeighborsClassifier(n_neighbors=5, metric=metric).fit(X_train, train["topic"])
    doan = knn.predict(X_val)
    print(f"k = 5, {metric:<9}: accuracy hạng mục {np.mean(doan == val['topic']):.4f}; "
          f"số câu bị đoán 'khác': {np.sum(doan == 3)}")
    if metric == "euclidean":
        khoang_cach, vi_tri = knn.kneighbors(X_val[:1])
        print(f"  Câu '{val['sentence'].iloc[0]}': 5 láng giềng cách {khoang_cach[0].round(3)}")
        print("  là các câu:", train["sentence"].iloc[vi_tri[0]].tolist())

print("\n===== PHẦN 5 – BƯỚC 3: THỬ CÁC MÔ HÌNH THƯ VIỆN TRÊN VALIDATION =====")


def cac_cau_hinh():
    """Danh sách (tên mô hình, mô tả cấu hình, mô hình chưa học, có dùng trọng số câu cân bằng không)."""
    ds = []
    for k in [5, 15, 45]:
        ds.append(("kNN", f"k={k}, cosine", KNeighborsClassifier(n_neighbors=k, weights="distance", metric="cosine"), False))
    for la in [1, 5]:
        for cw in [None, "balanced"]:
            ds.append(("Cây quyết định", f"lá >= {la} câu, cân bằng={cw is not None}",
                       DecisionTreeClassifier(min_samples_leaf=la, class_weight=cw, random_state=42), False))
    for cw in [None, "balanced_subsample"]:
        ds.append(("Random Forest", f"300 cây, cân bằng={cw is not None}",
                   RandomForestClassifier(n_estimators=300, class_weight=cw, n_jobs=-1, random_state=42), False))
    for sau in [1, 3]:
        ds.append(("AdaBoost", f"300 cây sâu {sau}, cân bằng=True",
                   AdaBoostClassifier(DecisionTreeClassifier(max_depth=sau), n_estimators=300, random_state=42), True))
    for loss in ["hinge", "squared_hinge"]:
        for C in [0.1, 0.5, 1.0]:
            for cw in [None, "balanced"]:
                ds.append(("SVM tuyến tính", f"{loss}, C={C}, cân bằng={cw is not None}",
                           LinearSVC(C=C, loss=loss, class_weight=cw, max_iter=5000, random_state=42), False))
    for ham in ["logistic", "relu"]:
        ds.append(("MLP", f"100 nơ-ron {ham}, SGD + momentum, 20 vòng",
                   MLPClassifier((100,), activation=ham, solver="sgd", learning_rate_init=0.1, momentum=0.9,
                                 nesterovs_momentum=False, batch_size=64, max_iter=20, random_state=42), False))
    return ds


def thu_mo_hinh(nhan, ten_lop):
    """Học từng cấu hình trên train, chấm trên validation; trả về bảng kết quả."""
    trong_so_cau = compute_sample_weight("balanced", train[nhan])   # câu lớp nhỏ nặng hơn (dùng cho AdaBoost)
    dong = []
    for ten, cau_hinh, mh, dung_trong_so in cac_cau_hinh():
        bat_dau = time.perf_counter()
        if dung_trong_so:
            mh.fit(X_train, train[nhan], sample_weight=trong_so_cau)
        else:
            mh.fit(X_train, train[nhan])
        giay = time.perf_counter() - bat_dau
        kq = danh_gia(val[nhan], mh.predict(X_val), ten_lop)
        dong.append({"mô hình": ten, "cấu hình": cau_hinh, "giây học": round(giay, 1), **kq})
        print(f"  {ten:<15} {cau_hinh:<42} macro-F1 {kq['macro_f1']:.4f}  ({giay:.1f} giây)", flush=True)
    return pd.DataFrame(dong).round(4)


print("Cảm xúc:")
bang_cx = thu_mo_hinh("sentiment", TEN_CAM_XUC)
bang_cx.to_csv(THU_MUC / "bang10_mo_hinh_thu_vien_cam_xuc.csv", index=False, encoding="utf-8-sig")
print("\nHạng mục:")
bang_hm = thu_mo_hinh("topic", TEN_HANG_MUC)
bang_hm.to_csv(THU_MUC / "bang11_mo_hinh_thu_vien_hang_muc.csv", index=False, encoding="utf-8-sig")

print("\n===== PHẦN 5 – BƯỚC 4: SO SÁNH 8 MÔ HÌNH (MỖI MÔ HÌNH LẤY CẤU HÌNH TỐT NHẤT) =====")


def hai_mo_hinh_tu_viet(nhan, ten_lop, bang_nb, bang_sm):
    """Dựng lại Naive Bayes (Phần 3) và Softmax (Phần 4) tốt nhất từ bảng đã lưu, học và chấm lại."""
    nb = pd.read_csv(RESULTS / "naive_bayes" / bang_nb).iloc[0]
    sm = pd.read_csv(RESULTS / "softmax" / bang_sm).iloc[0]
    ung_vien = [
        ("Naive Bayes (tự viết)", f"{nb['biểu diễn']}, prior {nb['prior']}, alpha {nb['alpha']}",
         tao_bo_dem("dem", nhi_phan=(nb["biểu diễn"] == "nhị phân")),
         NaiveBayesTuViet(alpha=nb["alpha"], prior=nb["prior"])),
        ("Softmax (tự viết)", f"{sm['biểu diễn']}, trọng số lớp {sm['trọng số lớp']}, l2 {sm['l2']}",
         tao_bo_dem("dem" if sm["biểu diễn"] == "đếm" else "tfidf"),
         SoftmaxTuViet(l2=sm["l2"], trong_so_lop=None if sm["trọng số lớp"] == "không" else "can_bang")),
    ]
    dong = []
    for ten, cau_hinh, bd, mh in ung_vien:
        Xtr = bd.fit_transform(train["sentence"])
        bat_dau = time.perf_counter()
        mh.fit(Xtr, train[nhan])
        giay = time.perf_counter() - bat_dau
        kq = danh_gia(val[nhan], mh.predict(bd.transform(val["sentence"])), ten_lop)
        dong.append({"mô hình": ten, "cấu hình": cau_hinh, "giây học": round(giay, 1), **kq})
    return pd.DataFrame(dong).round(4)


bang_tong = []
for nhiem_vu, nhan, ten_lop, bang, bang_nb, bang_sm, lop_yeu in [
        ("cảm xúc", "sentiment", TEN_CAM_XUC, bang_cx, "bang4_chon_cau_hinh_cam_xuc.csv",
         "bang7_chon_cau_hinh_cam_xuc.csv", "F1 trung tính"),
        ("hạng mục", "topic", TEN_HANG_MUC, bang_hm, "bang5_chon_cau_hinh_hang_muc.csv",
         "bang8_chon_cau_hinh_hang_muc.csv", "F1 khác")]:
    tot_nhat = bang.loc[bang.groupby("mô hình", sort=False)["macro_f1"].idxmax()]   # mỗi mô hình 1 dòng tốt nhất
    tong = pd.concat([hai_mo_hinh_tu_viet(nhan, ten_lop, bang_nb, bang_sm), tot_nhat])
    tong = tong.sort_values("macro_f1", ascending=False)
    print(f"{nhiem_vu.capitalize()}:")
    print(tong[["mô hình", "cấu hình", "accuracy", "macro_f1", lop_yeu, "giây học"]].to_string(index=False), "\n")
    tong = tong.rename(columns={lop_yeu: "F1 lớp yếu nhất"})
    tong.insert(0, "nhiệm vụ", nhiem_vu)
    bang_tong.append(tong[["nhiệm vụ", "mô hình", "cấu hình", "accuracy", "macro_f1", "F1 lớp yếu nhất", "giây học"]])
bang_tong = pd.concat(bang_tong)
bang_tong.to_csv(THU_MUC / "bang12_so_sanh_8_mo_hinh.csv", index=False, encoding="utf-8-sig")

# Hình 8: macro-F1 của 8 mô hình, hai nhiệm vụ
ve = bang_tong.pivot(index="mô hình", columns="nhiệm vụ", values="macro_f1").sort_values("cảm xúc")
ax = ve[["cảm xúc", "hạng mục"]].plot(kind="barh", figsize=(8, 5.5))
for nhom in ax.containers:
    ax.bar_label(nhom, fmt="%.3f", fontsize=8, padding=2)
ax.set_xlim(0, 1)
ax.set_xlabel("macro-F1 trên validation")
ax.set_ylabel("")
ax.set_title("Hình 8. So sánh macro-F1 của 8 mô hình (validation)")
ax.legend(["Cảm xúc", "Hạng mục phản hồi"], loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=2)
plt.tight_layout()
plt.savefig(THU_MUC / "hinh8_so_sanh_8_mo_hinh.png", dpi=150)
plt.close()

print("===== PHẦN 5 – BƯỚC 5: CÁCH A (2 MÔ HÌNH) SO VỚI CÁCH B (1 MÔ HÌNH 12 LỚP) =====")
# Chỉ đổi cách đặt nhãn; cùng mô hình (SVM tuyến tính, C = 0.5), cùng biểu diễn TF-IDF
nhan_ghep = train["sentiment"] * 4 + train["topic"]      # 12 lớp ghép: cảm xúc × hạng mục
print("Số câu train của 12 lớp ghép (ít -> nhiều):", sorted(np.bincount(nhan_ghep).tolist()))
dong = []
for cw in [None, "balanced"]:
    doan_cx = LinearSVC(C=0.5, class_weight=cw, random_state=42).fit(X_train, train["sentiment"]).predict(X_val)
    doan_hm = LinearSVC(C=0.5, class_weight=cw, random_state=42).fit(X_train, train["topic"]).predict(X_val)
    doan_ghep = LinearSVC(C=0.5, class_weight=cw, random_state=42).fit(X_train, nhan_ghep).predict(X_val)
    for cach, cx, hm in [("A: 2 mô hình riêng", doan_cx, doan_hm),
                         ("B: 1 mô hình 12 lớp", doan_ghep // 4, doan_ghep % 4)]:   # tách lớp ghép về 2 nhãn
        dong.append({"cách": cach, "cân bằng lớp": cw is not None,
                     "macro-F1 cảm xúc": danh_gia(val["sentiment"], cx, TEN_CAM_XUC)["macro_f1"],
                     "macro-F1 hạng mục": danh_gia(val["topic"], hm, TEN_HANG_MUC)["macro_f1"],
                     "đúng cả hai nhãn": np.mean((cx == val["sentiment"]) & (hm == val["topic"]))})
bang_ab = pd.DataFrame(dong).round(4)
print(bang_ab.to_string(index=False))
bang_ab.to_csv(THU_MUC / "bang13_cach_a_so_voi_cach_b.csv", index=False, encoding="utf-8-sig")