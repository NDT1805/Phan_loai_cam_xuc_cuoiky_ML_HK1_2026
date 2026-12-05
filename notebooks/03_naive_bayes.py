from pathlib import Path
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.naive_bayes import MultinomialNB

# Thêm thư mục gốc vào danh sách tìm kiếm để import được src/
GOC = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(GOC))

from src.du_lieu import doc_du_lieu, DATA_PROCESSED, RESULTS, TEN_CAM_XUC, TEN_HANG_MUC
from src.bieu_dien import tao_bo_dem
from src.naive_bayes import NaiveBayesTuViet
from src.danh_gia import danh_gia, ma_tran_nham_lan

pd.set_option("display.width", 200)
pd.set_option("display.max_columns", None)
THU_MUC_NB = RESULTS / "naive_bayes"
THU_MUC_NB.mkdir(parents=True, exist_ok=True)

print("===== PHẦN 3 – BƯỚC 1: VÍ DỤ ĐỂ ĐỐI CHIẾU =====")
cau_vd = ["dạy hay", "dạy rất hay", "dạy chán", "phòng nóng chán"]
nhan_vd = [2, 2, 0, 0]
bo_dem_vd = tao_bo_dem("dem", ngram=(1, 1), min_df=1)
X_vd = bo_dem_vd.fit_transform(cau_vd)
print(pd.DataFrame(X_vd.toarray(), index=cau_vd, columns=bo_dem_vd.get_feature_names_out()))

nb_vd = NaiveBayesTuViet(alpha=1.0).fit(X_vd, nhan_vd)
diem_vd = nb_vd.diem_log(bo_dem_vd.transform(["dạy hay"]))[0]
xs_vd = nb_vd.predict_proba(bo_dem_vd.transform(["dạy hay"]))[0]
for ma, diem, xs in zip(nb_vd.classes_, diem_vd, xs_vd):
    print(f"'dạy hay' | {TEN_CAM_XUC[ma]:<9}: điểm log = {diem:.4f}, xác suất = {xs:.3f}")
assert abs(diem_vd[0] - (-4.7958)) < 1e-3 and abs(diem_vd[1] - (-3.2917)) < 1e-3, "Sai so với tính tay"

print("\n===== PHẦN 3 – BƯỚC 2: BIẾN CHỮ THÀNH SỐ (BAG-OF-WORDS) =====")
train, val, test = doc_du_lieu(DATA_PROCESSED)
bo_dem = tao_bo_dem("dem")                         # từ đơn + cặp từ, bỏ cụm xuất hiện < 2 lần
X_train = bo_dem.fit_transform(train["sentence"])  # học bộ từ vựng CHỈ trên train
X_val = bo_dem.transform(val["sentence"])          # validation dùng lại bộ từ vựng của train
tu_vung = bo_dem.get_feature_names_out()
so_o_khac_0 = X_train.nnz
tong_so_o = X_train.shape[0] * X_train.shape[1]
print(f"Kích thước X_train: {X_train.shape} (câu × từ vựng), X_val: {X_val.shape}")
print(f"Số ô khác 0: {so_o_khac_0} / {tong_so_o} = {so_o_khac_0 / tong_so_o * 100:.3f}% -> dữ liệu rất thưa")
cau_mau = val["sentence"].iloc[0]
vec_mau = X_val[0]
print(f"Câu mẫu: {cau_mau}")
print("  Các cột khác 0:", {tu_vung[j]: int(v) for j, v in zip(vec_mau.indices, vec_mau.data)})
print("  'không hay' có trong từ vựng:", "không hay" in bo_dem.vocabulary_)

print("\n===== PHẦN 3 – BƯỚC 3: NAIVE BAYES TỰ VIẾT SO VỚI SCIKIT-LEARN (CẢM XÚC) =====")
y_train, y_val = train["sentiment"], val["sentiment"]
nb_tu_viet = NaiveBayesTuViet(alpha=1.0).fit(X_train, y_train)
nb_thu_vien = MultinomialNB(alpha=1.0).fit(X_train, y_train)
doan_tu_viet = nb_tu_viet.predict(X_val)
doan_thu_vien = nb_thu_vien.predict(X_val)
lech_xs = np.abs(nb_tu_viet.predict_proba(X_val) - nb_thu_vien.predict_proba(X_val)).max()
print(f"Dự đoán giống nhau: {(doan_tu_viet == doan_thu_vien).mean() * 100:.2f}% ; xác suất lệch tối đa: {lech_xs:.2e}")
print("Tự viết (validation):", {k: round(v, 4) for k, v in danh_gia(y_val, doan_tu_viet, TEN_CAM_XUC).items()})


def thu_cau_hinh(nhan, ten_lop):
    """Thử các cấu hình Naive Bayes, chấm trên validation, trả về bảng xếp theo macro-F1."""
    dong = []
    for bieu_dien in ["đếm", "nhị phân"]:
        bd = tao_bo_dem("dem", nhi_phan=(bieu_dien == "nhị phân"))
        Xtr = bd.fit_transform(train["sentence"])
        Xva = bd.transform(val["sentence"])
        for prior in ["du_lieu", "deu"]:
            for alpha in [0.1, 0.3, 0.5, 1.0, 2.0]:
                mh = NaiveBayesTuViet(alpha=alpha, prior=prior).fit(Xtr, train[nhan])
                kq = danh_gia(val[nhan], mh.predict(Xva), ten_lop)
                dong.append({"biểu diễn": bieu_dien, "prior": prior, "alpha": alpha, **kq})
    return pd.DataFrame(dong).sort_values("macro_f1", ascending=False).round(4)


print("\n===== PHẦN 3 – BƯỚC 4: CHỌN CẤU HÌNH TRÊN VALIDATION (CẢM XÚC) =====")
bang_cx = thu_cau_hinh("sentiment", TEN_CAM_XUC)
print(bang_cx.head(6).to_string(index=False))
bang_cx.to_csv(THU_MUC_NB / "bang4_chon_cau_hinh_cam_xuc.csv", index=False, encoding="utf-8-sig")
tot_nhat_cx = bang_cx.iloc[0]
print("-> Chọn:", tot_nhat_cx[["biểu diễn", "prior", "alpha"]].to_dict())

# Bảng 6: lưới prior × alpha (biểu diễn đếm) để tách tác động của từng yếu tố
luoi = bang_cx[bang_cx["biểu diễn"] == "đếm"].pivot(index="alpha", columns="prior", values=["macro_f1", "F1 trung tính"])
print("\nLưới prior × alpha (biểu diễn đếm):")
print(luoi)
luoi.to_csv(THU_MUC_NB / "bang6_luoi_prior_alpha_cam_xuc.csv", encoding="utf-8-sig")

# Vì sao alpha lớn làm hại lớp nhỏ: tỷ lệ "đếm giả" alpha*|V| trong mẫu số của từng lớp
so_tu_vung = X_train.shape[1]
print(f"\nPhần đếm giả alpha × |V| (|V| = {so_tu_vung}) chiếm bao nhiêu trong mẫu số của mỗi lớp:")
for ma, N in zip(nb_tu_viet.classes_, nb_tu_viet.dem_tu_.sum(axis=1)):
    ty_le = [a * so_tu_vung / (N + a * so_tu_vung) * 100 for a in [0.5, 1.0, 2.0]]
    print(f"  {TEN_CAM_XUC[ma]:<10}: {int(N):>6} lượt từ; alpha 0.5 / 1 / 2 -> {ty_le[0]:.1f}% / {ty_le[1]:.1f}% / {ty_le[2]:.1f}%")

print("\n===== PHẦN 3 – BƯỚC 5: CHỌN CẤU HÌNH TRÊN VALIDATION (HẠNG MỤC) =====")
bang_hm = thu_cau_hinh("topic", TEN_HANG_MUC)
print(bang_hm.head(6).to_string(index=False))
bang_hm.to_csv(THU_MUC_NB / "bang5_chon_cau_hinh_hang_muc.csv", index=False, encoding="utf-8-sig")
tot_nhat_hm = bang_hm.iloc[0]
print("-> Chọn:", tot_nhat_hm[["biểu diễn", "prior", "alpha"]].to_dict())


def huan_luyen_tot_nhat(cau_hinh, nhan):
    """Huấn luyện lại mô hình theo cấu hình tốt nhất, trả về mô hình, bộ đếm, dự đoán validation."""
    bd = tao_bo_dem("dem", nhi_phan=(cau_hinh["biểu diễn"] == "nhị phân"))
    Xtr = bd.fit_transform(train["sentence"])
    mh = NaiveBayesTuViet(alpha=cau_hinh["alpha"], prior=cau_hinh["prior"]).fit(Xtr, train[nhan])
    return mh, bd, mh.predict(bd.transform(val["sentence"]))


print("\n===== PHẦN 3 – BƯỚC 6: MA TRẬN NHẦM LẪN VÀ TỪ ĐẶC TRƯNG (VALIDATION) =====")
mh_cx, bd_cx, doan_cx = huan_luyen_tot_nhat(tot_nhat_cx, "sentiment")
mh_hm, bd_hm, doan_hm = huan_luyen_tot_nhat(tot_nhat_hm, "topic")
mt_cx = ma_tran_nham_lan(y_val, doan_cx, TEN_CAM_XUC)
mt_hm = ma_tran_nham_lan(val["topic"], doan_hm, TEN_HANG_MUC)
print(mt_cx, "\n")
print(mt_hm)

# Hình 5: hai ma trận nhầm lẫn
fig, cac_ax = plt.subplots(1, 2, figsize=(13, 4.8))
for ax, mt, tieu_de in [(cac_ax[0], mt_cx, "Cảm xúc"), (cac_ax[1], mt_hm, "Hạng mục phản hồi")]:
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
    ax.set_title(f"{tieu_de} (validation)")
fig.suptitle("Hình 5. Ma trận nhầm lẫn của Naive Bayes tự viết")
plt.tight_layout()
plt.savefig(THU_MUC_NB / "hinh5_ma_tran_nham_lan_nb.png", dpi=150)
plt.close()

# Từ đặc trưng: log P(từ | lớp) cao hơn hẳn trung bình các lớp còn lại (chỉ xét cụm gặp >= 5 lần trong lớp)
tu_vung_cx = bd_cx.get_feature_names_out()
log_lk = mh_cx.log_likelihood_
print("\nTừ đặc trưng nhất của mỗi lớp cảm xúc (số lần gặp trong lớp):")
for j, ma in enumerate(mh_cx.classes_):
    chenh = log_lk[j] - np.delete(log_lk, j, axis=0).mean(axis=0)
    chenh = np.where(mh_cx.dem_tu_[j] >= 5, chenh, -np.inf)   # bỏ cụm quá hiếm, dễ là nhiễu
    top = np.argsort(-chenh, kind="stable")[:10]
    print(f"  {TEN_CAM_XUC[ma]:<10}: {', '.join(f'{tu_vung_cx[t]} ({int(mh_cx.dem_tu_[j][t])})' for t in top)}")