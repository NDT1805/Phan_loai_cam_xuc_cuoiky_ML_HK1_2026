from pathlib import Path
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression

# Thêm thư mục gốc vào danh sách tìm kiếm để import được src/
GOC = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(GOC))

from src.du_lieu import doc_du_lieu, DATA_PROCESSED, RESULTS, TEN_CAM_XUC, TEN_HANG_MUC
from src.bieu_dien import tao_bo_dem
from src.naive_bayes import NaiveBayesTuViet
from src.softmax import SoftmaxTuViet
from src.danh_gia import danh_gia, ma_tran_nham_lan, ve_ma_tran_nham_lan

pd.set_option("display.width", 200)
pd.set_option("display.max_columns", None)
THU_MUC_SM = RESULTS / "softmax"
THU_MUC_SM.mkdir(parents=True, exist_ok=True)

print("===== PHẦN 4 – BƯỚC 1: VÍ DỤ ĐỂ ĐỐI CHIẾU =====")
# Softmax của điểm [2, 1, 0]
xs = SoftmaxTuViet.softmax(np.array([[2.0, 1.0, 0.0]]))[0]
print("softmax([2, 1, 0]) =", xs.round(4))
assert np.allclose(xs, [0.6652, 0.2447, 0.0900], atol=1e-4), "Softmax sai so với tính tay"

# Một bước gradient descent trên 3 câu (học cả lô, không momentum, không L2)
cau_vd = ["dạy hay", "dạy chán", "dạy"]
nhan_vd = [2, 0, 1]
bo_dem_vd = tao_bo_dem("dem", ngram=(1, 1), min_df=1)
X_vd = bo_dem_vd.fit_transform(cau_vd)
print(pd.DataFrame(X_vd.toarray(), index=cau_vd, columns=bo_dem_vd.get_feature_names_out()))
mh_vd = SoftmaxTuViet(lr=1.0, so_vong=1, co_lo=3, momentum=0.0, l2=0.0).fit(X_vd, nhan_vd)
print("W sau 1 bước (hàng = từ, cột = tiêu cực, trung tính, tích cực):")
print(pd.DataFrame(mh_vd.W_, index=bo_dem_vd.get_feature_names_out(), columns=list(TEN_CAM_XUC.values())).round(4))
print("Loss trước -> sau:", np.round(mh_vd.lich_su_loss_, 4))
print("Xác suất 'dạy hay' sau 1 bước:", mh_vd.predict_proba(bo_dem_vd.transform(["dạy hay"]))[0].round(4))
assert np.allclose(mh_vd.W_, [[2/9, -1/9, -1/9], [0, 0, 0], [-1/9, -1/9, 2/9]]), "W sai so với tính tay"
assert abs(mh_vd.lich_su_loss_[0] - 1.0986) < 1e-3 and abs(mh_vd.lich_su_loss_[1] - 0.9590) < 1e-3, "Loss sai so với tính tay"

print("\n===== PHẦN 4 – BƯỚC 2: KIỂM TRA GRADIENT BẰNG ĐẠO HÀM SỐ =====")
rng = np.random.default_rng(0)
mh_kt = SoftmaxTuViet(l2=0.1)
mh_kt.W_, mh_kt.b_ = rng.normal(size=(3, 3)), rng.normal(size=3)   # trọng số ngẫu nhiên để kiểm tra
y_kt, s_kt = np.array([2, 0, 1]), np.array([1.0, 2.0, 0.5])
_, gW, gb = mh_kt._loss_va_gradient(X_vd, y_kt, s_kt)


def dao_ham_so(mang, h=1e-6):
    """Đạo hàm số của loss theo từng phần tử của mảng: (L(w + h) - L(w - h)) / 2h."""
    kq = np.zeros_like(mang)
    for vi_tri in np.ndindex(mang.shape):
        goc = mang[vi_tri]
        mang[vi_tri] = goc + h
        loss_cong = mh_kt._loss_va_gradient(X_vd, y_kt, s_kt)[0]
        mang[vi_tri] = goc - h
        loss_tru = mh_kt._loss_va_gradient(X_vd, y_kt, s_kt)[0]
        mang[vi_tri] = goc                     # trả lại giá trị cũ
        kq[vi_tri] = (loss_cong - loss_tru) / (2 * h)
    return kq


lech = max(np.abs(dao_ham_so(mh_kt.W_) - gW).max(), np.abs(dao_ham_so(mh_kt.b_) - gb).max())
print(f"Gradient công thức so với đạo hàm số: lệch lớn nhất {lech:.2e}")
assert lech < 1e-6, "Gradient sai"

print("\n===== PHẦN 4 – BƯỚC 3: CHỌN CẤU HÌNH TRÊN VALIDATION =====")
train, val, test = doc_du_lieu(DATA_PROCESSED)


def thu_cau_hinh(nhan, ten_lop):
    """Thử các cấu hình Softmax, chấm trên validation, trả về bảng xếp theo macro-F1."""
    dong = []
    for bieu_dien in ["đếm", "tfidf"]:
        bd = tao_bo_dem("dem" if bieu_dien == "đếm" else "tfidf")
        Xtr = bd.fit_transform(train["sentence"])
        Xva = bd.transform(val["sentence"])
        for trong_so in [None, "can_bang"]:
            for l2 in [1e-6, 1e-5, 1e-4]:
                mh = SoftmaxTuViet(l2=l2, trong_so_lop=trong_so).fit(Xtr, train[nhan])
                kq = danh_gia(val[nhan], mh.predict(Xva), ten_lop)
                dong.append({"biểu diễn": bieu_dien, "trọng số lớp": trong_so or "không", "l2": l2,
                             "loss cuối": mh.lich_su_loss_[-1], **kq})
    bang = pd.DataFrame(dong).sort_values("macro_f1", ascending=False)
    cot_so = [c for c in bang.columns if c not in ("biểu diễn", "trọng số lớp", "l2")]
    bang[cot_so] = bang[cot_so].round(4)
    return bang


def huan_luyen_lai(cau_hinh, nhan):
    """Huấn luyện lại theo một cấu hình, trả về mô hình, bộ biến đổi, X_train, X_val."""
    bd = tao_bo_dem("dem" if cau_hinh["biểu diễn"] == "đếm" else "tfidf")
    Xtr = bd.fit_transform(train["sentence"])
    trong_so = None if cau_hinh["trọng số lớp"] == "không" else "can_bang"
    mh = SoftmaxTuViet(l2=cau_hinh["l2"], trong_so_lop=trong_so).fit(Xtr, train[nhan])
    return mh, bd, Xtr, bd.transform(val["sentence"])


bang_cx = thu_cau_hinh("sentiment", TEN_CAM_XUC)
print("Cảm xúc:")
print(bang_cx.head(6).to_string(index=False))
bang_cx.to_csv(THU_MUC_SM / "bang7_chon_cau_hinh_cam_xuc.csv", index=False, encoding="utf-8-sig")
bang_hm = thu_cau_hinh("topic", TEN_HANG_MUC)
print("\nHạng mục:")
print(bang_hm.head(6).to_string(index=False))
bang_hm.to_csv(THU_MUC_SM / "bang8_chon_cau_hinh_hang_muc.csv", index=False, encoding="utf-8-sig")
tot_cx, tot_hm = bang_cx.iloc[0], bang_hm.iloc[0]
print("\n-> Chọn (cảm xúc):", tot_cx[["biểu diễn", "trọng số lớp", "l2"]].to_dict())
print("-> Chọn (hạng mục):", tot_hm[["biểu diễn", "trọng số lớp", "l2"]].to_dict())

print("\n===== PHẦN 4 – BƯỚC 4: SO VỚI SCIKIT-LEARN (CÙNG HÀM LOSS) =====")
mh_cx, bd_cx, Xtr_cx, Xva_cx = huan_luyen_lai(tot_cx, "sentiment")
# LogisticRegression cực tiểu hóa C*tổng loss + 0.5*||W||^2, tương đương l2 = 1 / (C * n)
thu_vien = LogisticRegression(C=1 / (mh_cx.l2 * len(train)), max_iter=5000,
                              class_weight="balanced" if mh_cx.trong_so_lop else None)
thu_vien.fit(Xtr_cx, train["sentiment"])
mh_thu_vien = SoftmaxTuViet(l2=mh_cx.l2, trong_so_lop=mh_cx.trong_so_lop)
mh_thu_vien.classes_, mh_thu_vien.W_, mh_thu_vien.b_ = thu_vien.classes_, thu_vien.coef_.T, thu_vien.intercept_
doan_tv, doan_lib = mh_cx.predict(Xva_cx), thu_vien.predict(Xva_cx)
print(f"Loss trên train: tự viết {mh_cx.tinh_loss(Xtr_cx, train['sentiment']):.4f}, "
      f"thư viện {mh_thu_vien.tinh_loss(Xtr_cx, train['sentiment']):.4f}")
print(f"Dự đoán giống nhau trên validation: {(doan_tv == doan_lib).mean() * 100:.2f}%")
print("Tự viết :", {k: round(v, 4) for k, v in danh_gia(val["sentiment"], doan_tv, TEN_CAM_XUC).items()})
print("Thư viện:", {k: round(v, 4) for k, v in danh_gia(val["sentiment"], doan_lib, TEN_CAM_XUC).items()})

print("\n===== PHẦN 4 – BƯỚC 5: ĐƯỜNG CONG LOSS =====")
mh_hm, bd_hm, Xtr_hm, Xva_hm = huan_luyen_lai(tot_hm, "topic")
for ten, mh in [("cảm xúc", mh_cx), ("hạng mục", mh_hm)]:
    print(f"{ten:<9}: loss theo vòng", np.round(mh.lich_su_loss_, 3))

# Hình 6: loss trên train sau mỗi vòng
fig, ax = plt.subplots(figsize=(8, 4.5))
for ten, mh in [("Cảm xúc", mh_cx), ("Hạng mục phản hồi", mh_hm)]:
    ax.plot(range(len(mh.lich_su_loss_)), mh.lich_su_loss_, marker="o", label=ten)
ax.set_xticks(range(0, len(mh_cx.lich_su_loss_), 2))
ax.set_xlabel("Vòng (epoch); vòng 0 = trước khi học")
ax.set_ylabel("Loss trên train (cross-entropy + L2)")
ax.set_title("Hình 6. Loss của Softmax tự viết qua các vòng học")
ax.legend()
plt.tight_layout()
plt.savefig(THU_MUC_SM / "hinh6_duong_cong_loss.png", dpi=150)
plt.close()

print("\n===== PHẦN 4 – BƯỚC 6: SO VỚI NAIVE BAYES, MA TRẬN NHẦM LẪN, TRỌNG SỐ =====")


def nb_phan_3(ten_bang, nhan):
    """Dựng lại Naive Bayes tốt nhất của Phần 3 (đọc cấu hình từ bảng đã lưu), trả về dự đoán validation."""
    ch = pd.read_csv(RESULTS / "naive_bayes" / ten_bang).iloc[0]
    bd = tao_bo_dem("dem", nhi_phan=(ch["biểu diễn"] == "nhị phân"))
    mh = NaiveBayesTuViet(alpha=ch["alpha"], prior=ch["prior"]).fit(bd.fit_transform(train["sentence"]), train[nhan])
    return mh.predict(bd.transform(val["sentence"]))


dong = []
for nhiem_vu, nhan, ten_lop, ten_bang, mh, Xva in [
        ("cảm xúc", "sentiment", TEN_CAM_XUC, "bang4_chon_cau_hinh_cam_xuc.csv", mh_cx, Xva_cx),
        ("hạng mục", "topic", TEN_HANG_MUC, "bang5_chon_cau_hinh_hang_muc.csv", mh_hm, Xva_hm)]:
    for mo_hinh, doan in [("Naive Bayes (Phần 3)", nb_phan_3(ten_bang, nhan)), ("Softmax tự viết", mh.predict(Xva))]:
        kq = danh_gia(val[nhan], doan, ten_lop)
        lop_yeu = "F1 trung tính" if nhan == "sentiment" else "F1 khác"
        dong.append({"nhiệm vụ": nhiem_vu, "mô hình": mo_hinh, "accuracy": kq["accuracy"],
                     "macro_f1": kq["macro_f1"], "F1 lớp yếu nhất": kq[lop_yeu]})
bang_ss = pd.DataFrame(dong).round(4)
print(bang_ss.to_string(index=False))
bang_ss.to_csv(THU_MUC_SM / "bang9_so_sanh_nb_softmax.csv", index=False, encoding="utf-8-sig")

# Hình 7: ma trận nhầm lẫn của Softmax
mt_cx = ma_tran_nham_lan(val["sentiment"], mh_cx.predict(Xva_cx), TEN_CAM_XUC)
mt_hm = ma_tran_nham_lan(val["topic"], mh_hm.predict(Xva_hm), TEN_HANG_MUC)
print("\n", mt_cx, "\n")
print(mt_hm)
ve_ma_tran_nham_lan([(mt_cx, "Cảm xúc (validation)"), (mt_hm, "Hạng mục phản hồi (validation)")],
                    "Hình 7. Ma trận nhầm lẫn của Softmax tự viết", THU_MUC_SM / "hinh7_ma_tran_nham_lan_softmax.png")

# Trọng số lớn nhất của mỗi lớp cảm xúc (chỉ xét cụm có trong >= 5 câu của lớp, tránh cụm hiếm)
tu_vung_cx = bd_cx.get_feature_names_out()
y_train_cx = train["sentiment"].to_numpy()
print("\nTừ có trọng số lớn nhất của mỗi lớp cảm xúc (trọng số; số câu của lớp có chứa cụm):")
for j, ma in enumerate(mh_cx.classes_):
    so_cau = np.asarray((Xtr_cx[y_train_cx == ma] > 0).sum(axis=0)).ravel()
    top = np.argsort(-np.where(so_cau >= 5, mh_cx.W_[:, j], -np.inf), kind="stable")[:10]
    print(f"  {TEN_CAM_XUC[ma]:<10}: {', '.join(f'{tu_vung_cx[t]} ({mh_cx.W_[t, j]:.2f}; {so_cau[t]})' for t in top)}")
    khong_loc = np.argsort(-mh_cx.W_[:, j], kind="stable")[:10]   # nếu không lọc thì 10 cụm đầu có trong bao nhiêu câu
    print(f"  {'':<10}  (không lọc: 10 cụm đầu có trong {[int(so_cau[t]) for t in khong_loc]} câu)")