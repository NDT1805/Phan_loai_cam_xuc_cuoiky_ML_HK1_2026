from pathlib import Path
import re
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.svm import LinearSVC

# Thêm thư mục gốc vào danh sách tìm kiếm để import được src/
GOC = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(GOC))

from src.du_lieu import doc_du_lieu, DATA_PROCESSED, RESULTS, TEN_CAM_XUC, TEN_HANG_MUC
from src.bieu_dien import tao_bo_dem
from src.naive_bayes import NaiveBayesTuViet
from src.softmax import SoftmaxTuViet
from src.danh_gia import danh_gia, ma_tran_nham_lan, ve_ma_tran_nham_lan, bootstrap_macro_f1

pd.set_option("display.width", 200)
pd.set_option("display.max_columns", None)
THU_MUC = RESULTS / "thi_nghiem"
THU_MUC.mkdir(parents=True, exist_ok=True)

train, val, test = doc_du_lieu(DATA_PROCESSED)

# Mỗi nhiệm vụ: tên, cột nhãn, tên lớp, bảng đã lưu của Naive Bayes / Softmax / mô hình thư viện, lớp yếu nhất
NHIEM_VU = [
    ("cảm xúc", "sentiment", TEN_CAM_XUC, "bang4_chon_cau_hinh_cam_xuc.csv",
     "bang7_chon_cau_hinh_cam_xuc.csv", "bang10_mo_hinh_thu_vien_cam_xuc.csv", "F1 trung tính"),
    ("hạng mục", "topic", TEN_HANG_MUC, "bang5_chon_cau_hinh_hang_muc.csv",
     "bang8_chon_cau_hinh_hang_muc.csv", "bang11_mo_hinh_thu_vien_hang_muc.csv", "F1 khác"),
]
VAI_TRO = {"Softmax": "chính", "SVM": "đối chứng", "Naive Bayes": "đối chứng"}
CAC_RANDOM_STATE = list(range(10))   # 10 giá trị random_state để đo độ dao động của Softmax

print("===== PHẦN 6 – BƯỚC 1: DỰNG LẠI 3 MÔ HÌNH  VÀ KIỂM TRA LẠI TRÊN VALIDATION =====")


def doc_cau_hinh(bang_nb, bang_sm, bang_tv):
    """Đọc cấu hình đã chọn ở Phần 3, 4, 5 từ các bảng đã lưu ."""
    sm = pd.read_csv(RESULTS / "softmax" / bang_sm).iloc[0]
    nb = pd.read_csv(RESULTS / "naive_bayes" / bang_nb).iloc[0]
    tv = pd.read_csv(RESULTS / "mo_hinh_thu_vien" / bang_tv)
    svm = tv.loc[tv.loc[tv["mô hình"] == "SVM tuyến tính", "macro_f1"].idxmax()]   # chọn như Phần 5
    loss, chu_c, chu_cb = svm["cấu hình"].split(", ")       # ví dụ "squared_hinge, C=1.0, cân bằng=True"
    return {
        "Softmax": {"biểu diễn": sm["biểu diễn"], "trọng số lớp": sm["trọng số lớp"], "l2": sm["l2"],
                    "đã lưu": sm["macro_f1"]},
        "SVM": {"loss": loss, "C": float(chu_c.split("=")[1]), "cân bằng": chu_cb.endswith("True"),
                "đã lưu": svm["macro_f1"]},
        "Naive Bayes": {"biểu diễn": nb["biểu diễn"], "prior": nb["prior"], "alpha": nb["alpha"],
                        "đã lưu": nb["macro_f1"]},
    }


def tao_mo_hinh(ten, ch, random_state=42):
    """Tạo MỚI bộ biểu diễn và mô hình (chưa học) theo cấu hình ch; random_state chỉ ảnh hưởng tới Softmax."""
    if ten == "Softmax":
        return (tao_bo_dem("dem" if ch["biểu diễn"] == "đếm" else "tfidf"),
                SoftmaxTuViet(l2=ch["l2"], trong_so_lop=None if ch["trọng số lớp"] == "không" else "can_bang",
                              random_state=random_state))
    if ten == "SVM":
        return (tao_bo_dem("tfidf"),
                LinearSVC(loss=ch["loss"], C=ch["C"], class_weight="balanced" if ch["cân bằng"] else None,
                          max_iter=5000, random_state=42))
    return (tao_bo_dem("dem", nhi_phan=(ch["biểu diễn"] == "nhị phân")),
            NaiveBayesTuViet(alpha=ch["alpha"], prior=ch["prior"]))


cau_hinh = {}    # nhiệm vụ -> {tên mô hình: cấu hình}
mo_hinh = {}     # (nhiệm vụ, tên) -> (bộ biểu diễn, mô hình đã học)
doan_val = {}    # (nhiệm vụ, tên) -> dự đoán trên validation
for nhiem_vu, nhan, ten_lop, bang_nb, bang_sm, bang_tv, lop_yeu in NHIEM_VU:
    cau_hinh[nhiem_vu] = doc_cau_hinh(bang_nb, bang_sm, bang_tv)
    print(f"{nhiem_vu.capitalize()}:")
    for ten, ch in cau_hinh[nhiem_vu].items():
        bd, mh = tao_mo_hinh(ten, ch)
        mh.fit(bd.fit_transform(train["sentence"]), train[nhan])     # học CHỈ trên train
        doan_val[nhiem_vu, ten] = mh.predict(bd.transform(val["sentence"]))
        mo_hinh[nhiem_vu, ten] = (bd, mh)
        kq = danh_gia(val[nhan], doan_val[nhiem_vu, ten], ten_lop)
        mo_ta = ", ".join(f"{k} {v}" for k, v in ch.items() if k != "đã lưu")
        print(f"  {ten:<12} ({VAI_TRO[ten]:<9}) {mo_ta:<45} macro-F1 validation {kq['macro_f1']:.4f}"
              f"  (bảng đã lưu: {ch['đã lưu']:.4f})")
        assert abs(kq["macro_f1"] - ch["đã lưu"]) < 1e-4, f"{ten}: dựng lại không khớp kết quả đã lưu"
print("-> Dựng lại đúng 3 mô hình đã chọn (khớp bảng đã lưu).")

print("\n===== PHẦN 6 – BƯỚC 2: SOFTMAX THAY ĐỔI BAO NHIÊU KHI ĐỔI RANDOM_STATE (VALIDATION) =====")
# random_state quyết định cách shuffle dữ liệu mỗi epoch -> các mini-batch khác nhau -> một bộ W hơi khác
softmax_rs = {}  # nhiệm vụ -> (bộ biểu diễn, danh sách 10 mô hình theo random_state)
dong_rs = []
for nhiem_vu, nhan, ten_lop, bang_nb, bang_sm, bang_tv, lop_yeu in NHIEM_VU:
    ch = cau_hinh[nhiem_vu]["Softmax"]
    bd, _ = tao_mo_hinh("Softmax", ch)
    X_tr, X_va = bd.fit_transform(train["sentence"]), bd.transform(val["sentence"])   # biểu diễn không phụ thuộc random_state
    cac_mh = []
    for rs in CAC_RANDOM_STATE:
        _, mh = tao_mo_hinh("Softmax", ch, rs)
        mh.fit(X_tr, train[nhan])
        kq = danh_gia(val[nhan], mh.predict(X_va), ten_lop)
        cac_mh.append(mh)
        dong_rs.append({"nhiệm vụ": nhiem_vu, "random_state": rs, "macro-F1 validation": kq["macro_f1"],
                        "F1 lớp yếu nhất validation": kq[lop_yeu]})
    softmax_rs[nhiem_vu] = (bd, cac_mh)
    diem = pd.DataFrame(dong_rs).query("`nhiệm vụ` == @nhiem_vu")["macro-F1 validation"]
    diem_42 = danh_gia(val[nhan], doan_val[nhiem_vu, "Softmax"], ten_lop)["macro_f1"]
    diem_svm = danh_gia(val[nhan], doan_val[nhiem_vu, "SVM"], ten_lop)["macro_f1"]
    print(f"{nhiem_vu.capitalize():<9}: 10 giá trị random_state -> trung bình {diem.mean():.4f}, độ lệch chuẩn {diem.std():.4f}, "
          f"thấp nhất {diem.min():.4f}, cao nhất {diem.max():.4f}")
    print(f"           random_state = 42 (mô hình đã chọn): {diem_42:.4f}, cao hơn {(diem < diem_42).sum()}/10 giá trị trên; "
          f"SVM (không phụ thuộc random_state): {diem_svm:.4f}")

print("\n===== PHẦN 6 – BƯỚC 3: LEARNING CURVE CỦA SOFTMAX (TRAIN SO VỚI VALIDATION) =====")
# Học trên 10% ... 100% train; phần nhỏ nằm trong phần lớn; mỗi điểm = trung bình 3 giá trị random_state cho bớt dao động
TY_LE = [0.1, 0.2, 0.4, 0.6, 0.8, 1.0]
thu_tu = np.random.default_rng(42).permutation(len(train))
dong = []
for nhiem_vu, nhan, ten_lop, *_ in NHIEM_VU:          # *_ : bỏ qua các phần tử còn lại của bộ
    for ty_le in TY_LE:
        phan = train.iloc[np.sort(thu_tu[:round(ty_le * len(train))])]   # giữ thứ tự câu như file gốc
        for rs in CAC_RANDOM_STATE[:3]:
            bd, mh = tao_mo_hinh("Softmax", cau_hinh[nhiem_vu]["Softmax"], rs)
            X_phan = bd.fit_transform(phan["sentence"])     # từ vựng học lại trên đúng phần train đang dùng
            mh.fit(X_phan, phan[nhan])
            kq_tr = danh_gia(phan[nhan], mh.predict(X_phan), ten_lop)
            kq_va = danh_gia(val[nhan], mh.predict(bd.transform(val["sentence"])), ten_lop)
            dong.append({"nhiệm vụ": nhiem_vu, "số câu train": len(phan),
                         "accuracy train": kq_tr["accuracy"], "accuracy validation": kq_va["accuracy"],
                         "macro-F1 train": kq_tr["macro_f1"], "macro-F1 validation": kq_va["macro_f1"]})
duong_hoc = pd.DataFrame(dong).groupby(["nhiệm vụ", "số câu train"], sort=False).mean().reset_index()
duong_hoc["khoảng cách macro-F1"] = duong_hoc["macro-F1 train"] - duong_hoc["macro-F1 validation"]
duong_hoc = duong_hoc.round(4)
print(duong_hoc.to_string(index=False))
duong_hoc.to_csv(THU_MUC / "bang15_learning_curve.csv", index=False, encoding="utf-8-sig")

# Hình 9: hai đường (train, validation) cho mỗi nhiệm vụ; mũi tên = khoảng cách khi dùng 100% train
fig, cac_ax = plt.subplots(1, 2, figsize=(12, 4.6), sharey=True)
for ax, (nhiem_vu, *_) in zip(cac_ax, NHIEM_VU):
    d = duong_hoc[duong_hoc["nhiệm vụ"] == nhiem_vu]
    ax.plot(d["số câu train"], d["macro-F1 train"], "o-", lw=2, ms=7, label="train")
    ax.plot(d["số câu train"], d["macro-F1 validation"], "s-", lw=2, ms=7, label="validation")
    cuoi = d.iloc[-1]
    ax.annotate("", xy=(cuoi["số câu train"], cuoi["macro-F1 validation"]),
                xytext=(cuoi["số câu train"], cuoi["macro-F1 train"]), arrowprops={"arrowstyle": "<->"})
    ax.text(cuoi["số câu train"] * 0.97, (cuoi["macro-F1 train"] + cuoi["macro-F1 validation"]) / 2,
            f"cách {cuoi['khoảng cách macro-F1']:.2f}", ha="right", va="center")
    ax.set_title(nhiem_vu.capitalize())
    ax.set_xlabel("Số câu train dùng để học")
    ax.grid(alpha=0.3)
cac_ax[0].set_ylabel("macro-F1 (trung bình 3 random_state)")
cac_ax[0].legend(loc="lower right")
fig.suptitle("Hình 9. Learning curve của Softmax: train so với validation")
plt.tight_layout()
plt.savefig(THU_MUC / "hinh9_learning_curve.png", dpi=150)
plt.close()

print("\n===== PHẦN 6 – BƯỚC 4: BOOTSTRAP 1.000 LẦN – ĐỘ DAO ĐỘNG CỦA MACRO-F1 THEO BỘ CÂU CHẤM (VALIDATION) =====")


def tom_tat_bootstrap(diem_goc, bs, nhiem_vu, tap):
    """Tóm tắt bootstrap: độ lệch chuẩn, khoảng tin cậy 95% của từng mô hình và của hiệu Softmax - đối chứng."""
    dong = []
    for ten in bs.columns:
        dong.append({"nhiệm vụ": nhiem_vu, "tập": tap, "so sánh": ten, "macro-F1": diem_goc[ten],
                     "độ lệch chuẩn": bs[ten].std(),
                     "khoảng tin cậy 95% từ": bs[ten].quantile(0.025), "đến": bs[ten].quantile(0.975)})
    for doi_chung in ["SVM", "Naive Bayes"]:
        hieu = bs["Softmax"] - bs[doi_chung]          # cùng một bộ câu rút -> so theo cặp
        dong.append({"nhiệm vụ": nhiem_vu, "tập": tap, "so sánh": f"Softmax - {doi_chung}",
                     "macro-F1": diem_goc["Softmax"] - diem_goc[doi_chung], "độ lệch chuẩn": hieu.std(),
                     "khoảng tin cậy 95% từ": hieu.quantile(0.025), "đến": hieu.quantile(0.975),
                     "% lần Softmax cao hơn": (hieu > 0).mean() * 100})
    return pd.DataFrame(dong)


bang_bs = []
for nhiem_vu, nhan, ten_lop, *_ in NHIEM_VU:
    du_doan = {ten: doan_val[nhiem_vu, ten] for ten in cau_hinh[nhiem_vu]}
    diem_goc = {ten: danh_gia(val[nhan], d, ten_lop)["macro_f1"] for ten, d in du_doan.items()}
    bang_bs.append(tom_tat_bootstrap(diem_goc, bootstrap_macro_f1(val[nhan], du_doan, ten_lop), nhiem_vu, "validation"))
print(pd.concat(bang_bs).round(4).to_string(index=False))

print("\n===== PHẦN 6 – BƯỚC 5: CHẤM TEST MỘT LẦN (MÔ HÌNH ĐÃ CHỐT TỪ TRƯỚC) =====")
print("Chốt trước khi mở test: Softmax là mô hình chính; SVM tuyến tính và Naive Bayes là đối chứng (baseline).")
doan_test = {}
dong = []
for nhiem_vu, nhan, ten_lop, bang_nb, bang_sm, bang_tv, lop_yeu in NHIEM_VU:
    for ten in cau_hinh[nhiem_vu]:
        bd, mh = mo_hinh[nhiem_vu, ten]
        doan_test[nhiem_vu, ten] = mh.predict(bd.transform(test["sentence"]))   # test chỉ transform
    du_doan = {ten: doan_test[nhiem_vu, ten] for ten in cau_hinh[nhiem_vu]}
    diem_goc = {ten: danh_gia(test[nhan], d, ten_lop)["macro_f1"] for ten, d in du_doan.items()}
    bs = tom_tat_bootstrap(diem_goc, bootstrap_macro_f1(test[nhan], du_doan, ten_lop), nhiem_vu, "test")
    bang_bs.append(bs)
    for ten in cau_hinh[nhiem_vu]:
        kq_va = danh_gia(val[nhan], doan_val[nhiem_vu, ten], ten_lop)
        kq_te = danh_gia(test[nhan], doan_test[nhiem_vu, ten], ten_lop)
        khoang = bs[bs["so sánh"] == ten].iloc[0]
        dong.append({"nhiệm vụ": nhiem_vu, "mô hình": ten, "vai trò": VAI_TRO[ten],
                     "accuracy validation": kq_va["accuracy"], "accuracy test": kq_te["accuracy"],
                     "macro-F1 validation": kq_va["macro_f1"], "macro-F1 test": kq_te["macro_f1"],
                     "khoảng tin cậy 95% test từ": khoang["khoảng tin cậy 95% từ"], "đến": khoang["đến"],
                     "F1 lớp yếu nhất validation": kq_va[lop_yeu], "F1 lớp yếu nhất test": kq_te[lop_yeu]})
    # Softmax với 10 giá trị random_state trên test (học ở Bước 2, giờ mới chấm)
    bd, cac_mh = softmax_rs[nhiem_vu]
    X_te = bd.transform(test["sentence"])
    for rs, mh in zip(CAC_RANDOM_STATE, cac_mh):
        kq = danh_gia(test[nhan], mh.predict(X_te), ten_lop)
        dong_cu = next(r for r in dong_rs if r["nhiệm vụ"] == nhiem_vu and r["random_state"] == rs)
        dong_cu.update({"macro-F1 test": kq["macro_f1"], "F1 lớp yếu nhất test": kq[lop_yeu]})
ket_qua_test = pd.DataFrame(dong).round(4)
print("Ba mô hình đã chốt (Softmax dùng random_state = 42):")
print(ket_qua_test.to_string(index=False))
ket_qua_test.to_csv(THU_MUC / "bang17_ket_qua_test.csv", index=False, encoding="utf-8-sig")

bang_rs = pd.DataFrame(dong_rs).round(4)
bang_rs.to_csv(THU_MUC / "bang14_softmax_theo_random_state.csv", index=False, encoding="utf-8-sig")
print("\nSoftmax theo 10 giá trị random_state (trung bình ± độ lệch chuẩn):")
for nhiem_vu, d in bang_rs.groupby("nhiệm vụ", sort=False):
    svm_te = ket_qua_test.query("`nhiệm vụ` == @nhiem_vu and `mô hình` == 'SVM'")["macro-F1 test"].iloc[0]
    print(f"  {nhiem_vu:<9}: validation {d['macro-F1 validation'].mean():.4f} ± {d['macro-F1 validation'].std():.4f}"
          f" | test {d['macro-F1 test'].mean():.4f} ± {d['macro-F1 test'].std():.4f}"
          f" (thấp nhất {d['macro-F1 test'].min():.4f}, cao nhất {d['macro-F1 test'].max():.4f}) | SVM test {svm_te:.4f}")

bang_bs = pd.concat(bang_bs).round(4)
print("\nSo sánh theo cặp trên test (bootstrap, Softmax random_state = 42):")
print(bang_bs[(bang_bs["tập"] == "test") & bang_bs["so sánh"].str.contains(" - ")].to_string(index=False))
bang_bs.to_csv(THU_MUC / "bang16_bootstrap.csv", index=False, encoding="utf-8-sig")

print("\nSoftmax (random_state = 42) trên test, F1 từng lớp:")
for nhiem_vu, nhan, ten_lop, *_ in NHIEM_VU:
    kq = danh_gia(test[nhan], doan_test[nhiem_vu, "Softmax"], ten_lop)
    print(f"  {nhiem_vu:<9}", {k: round(v, 4) for k, v in kq.items()})
dung_ca_hai = np.mean((doan_test["cảm xúc", "Softmax"] == test["sentiment"].to_numpy())
                      & (doan_test["hạng mục", "Softmax"] == test["topic"].to_numpy()))
print(f"  Đúng cả hai nhãn (cảm xúc và hạng mục): {dung_ca_hai:.4f}")

# Hình 10: ma trận nhầm lẫn của Softmax trên test
ve_ma_tran_nham_lan([(ma_tran_nham_lan(test["sentiment"], doan_test["cảm xúc", "Softmax"], TEN_CAM_XUC), "Cảm xúc"),
                     (ma_tran_nham_lan(test["topic"], doan_test["hạng mục", "Softmax"], TEN_HANG_MUC), "Hạng mục phản hồi")],
                    "Hình 10. Ma trận nhầm lẫn của Softmax trên tập test",
                    THU_MUC / "hinh10_ma_tran_nham_lan_test.png")

print("\n===== PHẦN 6 – BƯỚC 6: KIỂM TRA ĐỘ VỮNG (ROBUSTNESS) – BỎ CÁC CÂU TEST GẦN TRÙNG TRAIN =====")


def chuan_hoa_so_sanh(cau):
    """Chỉ giữ các tiếng, bỏ dấu câu và khoảng trắng thừa (như Phần 1 – Bước 5)."""
    return " ".join(re.findall(r"\w+", cau))


cau_train_chuan = set(train["sentence"].map(chuan_hoa_so_sanh))
gan_trung = test["sentence"].map(chuan_hoa_so_sanh).isin(cau_train_chuan).to_numpy()
print(f"Câu test gần trùng train (sau khi làm sạch): {gan_trung.sum()} / {len(test)} ({gan_trung.mean() * 100:.1f}%)")
dong = []
for nhiem_vu, nhan, ten_lop, *_ in NHIEM_VU:
    y = test[nhan].to_numpy()
    for ten in cau_hinh[nhiem_vu]:
        d = doan_test[nhiem_vu, ten]
        dong.append({"nhiệm vụ": nhiem_vu, "mô hình": ten,
                     "macro-F1 cả test": danh_gia(y, d, ten_lop)["macro_f1"],
                     "macro-F1 bỏ câu gần trùng": danh_gia(y[~gan_trung], d[~gan_trung], ten_lop)["macro_f1"],
                     "accuracy riêng câu gần trùng": np.mean(d[gan_trung] == y[gan_trung])})
do_vung = pd.DataFrame(dong)
do_vung["chênh"] = do_vung["macro-F1 bỏ câu gần trùng"] - do_vung["macro-F1 cả test"]
do_vung = do_vung.round(4)
print(do_vung.to_string(index=False))
do_vung.to_csv(THU_MUC / "bang18_do_vung.csv", index=False, encoding="utf-8-sig")

print("\n===== TỔNG KẾT PHẦN 6: KẾT QUẢ TRÊN TEST =====")
for nhiem_vu, d in bang_rs.groupby("nhiệm vụ", sort=False):
    kq = ket_qua_test[ket_qua_test["nhiệm vụ"] == nhiem_vu].set_index("mô hình")
    print(f"{nhiem_vu.capitalize():<9}: Softmax (random_state = 42) {kq.loc['Softmax', 'macro-F1 test']:.3f} "
          f"[khoảng tin cậy 95%: {kq.loc['Softmax', 'khoảng tin cậy 95% test từ']:.3f} – {kq.loc['Softmax', 'đến']:.3f}]; "
          f"Softmax TB 10 random_state {d['macro-F1 test'].mean():.3f} ± {d['macro-F1 test'].std():.3f}; "
          f"SVM {kq.loc['SVM', 'macro-F1 test']:.3f}; Naive Bayes {kq.loc['Naive Bayes', 'macro-F1 test']:.3f}")