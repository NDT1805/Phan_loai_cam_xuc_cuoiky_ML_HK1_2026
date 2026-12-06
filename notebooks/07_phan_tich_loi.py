from pathlib import Path
import re
import sys
import numpy as np
import pandas as pd

# Thêm thư mục gốc vào danh sách tìm kiếm để import được src/
GOC = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(GOC))

from src.du_lieu import doc_du_lieu, DATA_PROCESSED, RESULTS, TEN_CAM_XUC, TEN_HANG_MUC
from src.bieu_dien import tao_bo_dem
from src.softmax import SoftmaxTuViet
from src.danh_gia import danh_gia
from src.ung_dung import luu_mo_hinh, tai_mo_hinh

pd.set_option("display.width", 200)
pd.set_option("display.max_columns", None)
pd.set_option("display.max_colwidth", 90)
THU_MUC = RESULTS / "phan_tich_loi"
THU_MUC.mkdir(parents=True, exist_ok=True)

train, val, test = doc_du_lieu(DATA_PROCESSED)
NHIEM_VU = [("cảm xúc", "sentiment", TEN_CAM_XUC, "bang7_chon_cau_hinh_cam_xuc.csv", "cam_xuc.pkl"),
            ("hạng mục", "topic", TEN_HANG_MUC, "bang8_chon_cau_hinh_hang_muc.csv", "hang_muc.pkl")]

print("===== PHẦN 7 – BƯỚC 1: HỌC LẠI MÔ HÌNH CHÍNH (SOFTMAX, random_state = 42) VÀ LƯU RA FILE =====")
ket_qua_p6 = pd.read_csv(RESULTS / "thi_nghiem" / "bang17_ket_qua_test.csv").query("`mô hình` == 'Softmax'")
mo_hinh = {}
for nhiem_vu, nhan, ten_lop, bang_sm, ten_file in NHIEM_VU:
    ch = pd.read_csv(RESULTS / "softmax" / bang_sm).iloc[0]                  # cấu hình đã chọn ở Phần 4
    vec = tao_bo_dem("dem" if ch["biểu diễn"] == "đếm" else "tfidf")
    mh = SoftmaxTuViet(l2=ch["l2"], trong_so_lop=None if ch["trọng số lớp"] == "không" else "can_bang")
    mh.fit(vec.fit_transform(train["sentence"]), train[nhan])                # học CHỈ trên train
    luu_mo_hinh(ten_file, vec, mh)
    vec, mh = tai_mo_hinh(ten_file)                                         # load lại từ file để kiểm tra
    diem = danh_gia(test[nhan], mh.predict(vec.transform(test["sentence"])), ten_lop)["macro_f1"]
    diem_p6 = ket_qua_p6.query("`nhiệm vụ` == @nhiem_vu")["macro-F1 test"].iloc[0]
    print(f"{nhiem_vu.capitalize():<9}: lưu models/{ten_file}; load lại, chấm test: macro-F1 {diem:.4f} (Phần 6: {diem_p6:.4f})")
    assert abs(diem - diem_p6) < 1e-4, "Mô hình lưu ra file không khớp mô hình đã chấm ở Phần 6"
    mo_hinh[nhiem_vu] = (vec, mh)
print("-> Mô hình trong models/ chính là mô hình đã chấm test ở Phần 6.")

print("\n===== PHẦN 7 – BƯỚC 2: ERROR ANALYSIS – CẢM XÚC (TEST) =====")
# Chỉ đọc để hiểu và viết báo cáo, KHÔNG sửa mô hình theo test
# Dùng re của Python, không dùng str.contains: pandas có cài pyarrow thì \b không nhận chữ có dấu (đ, à...)
TU_NOI = re.compile(r"\b(?:nhưng|tuy)\b")      # từ nối chỉ ý trái ngược
# Trong train, 70% câu có các từ chủ đề này là tiêu cực (cả train: 47%)
TU_CHU_DE = re.compile(r"\b(?:đề thi|giáo trình|thực hành|thời gian|slide|bài tập)\b")


def dac_diem_cau(nhiem_vu, nhan, ten_lop):
    """Mỗi câu test: nhãn thật, nhãn đoán, độ chắc chắn và vài đặc điểm của câu."""
    vec, mh = mo_hinh[nhiem_vu]
    xac_suat = mh.predict_proba(vec.transform(test["sentence"]))
    cac_tieng = test["sentence"].map(lambda s: re.findall(r"\w+", s))
    return pd.DataFrame({
        "câu": test["sentence"],
        "nhãn thật": test[nhan].map(ten_lop),
        "nhãn đoán": pd.Series(mh.classes_[xac_suat.argmax(axis=1)], index=test.index).map(ten_lop),
        "độ chắc chắn": xac_suat.max(axis=1),
        "số tiếng": cac_tieng.map(len),
        "có 'nhưng', 'tuy'": test["sentence"].map(lambda s: bool(TU_NOI.search(s))),
        "có từ chủ đề (đề thi, bài tập…)": test["sentence"].map(lambda s: bool(TU_CHU_DE.search(s))),
        "số tiếng ngoài vocabulary": cac_tieng.map(lambda ts: sum(t not in vec.vocabulary_ for t in ts)),
    })


def tom_tat_loi(bang):
    """Gom theo cặp (thật -> đoán): số câu, tỷ lệ có từng đặc điểm; dòng 'đoán đúng' để so sánh."""
    bang = bang.assign(loai=np.where(bang["nhãn thật"] == bang["nhãn đoán"], "đoán đúng",
                                     bang["nhãn thật"] + " -> " + bang["nhãn đoán"]))
    tom_tat = bang.groupby("loai").agg(
        so_cau=("câu", "size"),
        tu_noi=("có 'nhưng', 'tuy'", "mean"),
        tu_chu_de=("có từ chủ đề (đề thi, bài tập…)", "mean"),
        cau_ngan=("số tiếng", lambda s: (s <= 3).mean()),
        ngoai_vocab=("số tiếng ngoài vocabulary", lambda s: (s > 0).mean()),
        chac_chan=("độ chắc chắn", "mean"))
    tom_tat.columns = ["số câu", "% có 'nhưng', 'tuy'", "% có từ chủ đề (đề thi, bài tập…)",
                       "% câu ≤ 3 tiếng", "% có tiếng ngoài vocabulary", "độ chắc chắn trung bình"]
    for cot in tom_tat.columns[1:5]:
        tom_tat[cot] = (tom_tat[cot] * 100).round(1)
    tom_tat["độ chắc chắn trung bình"] = tom_tat["độ chắc chắn trung bình"].round(2)
    return tom_tat.sort_values("số câu", ascending=False), bang


bang_cx = dac_diem_cau("cảm xúc", "sentiment", TEN_CAM_XUC)
tom_tat_cx, bang_cx = tom_tat_loi(bang_cx)
print(tom_tat_cx.to_string())
tom_tat_cx.to_csv(THU_MUC / "bang19_loi_cam_xuc_test.csv", encoding="utf-8-sig")

for loai in ["trung tính -> tích cực", "trung tính -> tiêu cực", "tích cực -> tiêu cực", "tiêu cực -> tích cực"]:
    vd = bang_cx[bang_cx["loai"] == loai].sort_values("độ chắc chắn", ascending=False).head(5)
    print(f"\nVí dụ {loai} (độ chắc chắn cao nhất trước):")
    for _, d in vd.iterrows():
        print(f"  [{d['độ chắc chắn']:.2f}] {d['câu']}")

# File để nhóm tự đọc và xếp loại: nhãn có vẻ sai (label noise) / câu mơ hồ / mô hình sai thật
sai_cx = bang_cx[bang_cx["loai"] != "đoán đúng"].drop(columns="loai").assign(**{"nhóm tự xếp loại": ""})
sai_cx.sort_values(["nhãn thật", "nhãn đoán", "độ chắc chắn"], ascending=[True, True, False]).to_csv(
    THU_MUC / "cau_sai_cam_xuc_test.csv", index=False, encoding="utf-8-sig")
print(f"\n-> Đã lưu {len(sai_cx)} câu đoán sai vào results/phan_tich_loi/cau_sai_cam_xuc_test.csv để nhóm đọc và xếp loại.")


def do_chac_chan_vs_accuracy(bang, ten_file):
    """Chia câu theo mức độ chắc chắn; so độ chắc chắn trung bình với accuracy của từng mức."""
    muc = pd.cut(bang["độ chắc chắn"], [0, 0.6, 0.9, 1.0], labels=["≤ 60%", "60% – 90%", "trên 90%"])
    kq = bang.groupby(muc, observed=True).agg(
        so_cau=("câu", "size"), chac_chan=("độ chắc chắn", "mean"), dung=("loai", lambda s: (s == "đoán đúng").mean()))
    kq["% số câu"] = kq["so_cau"] / len(bang) * 100
    kq = kq.rename(columns={"so_cau": "số câu", "chac_chan": "độ chắc chắn trung bình", "dung": "accuracy"}).round(3)
    print(kq.to_string())
    print(f"Chung: độ chắc chắn trung bình {bang['độ chắc chắn'].mean():.3f}, accuracy {(bang['loai'] == 'đoán đúng').mean():.3f}")
    kq.to_csv(THU_MUC / ten_file, encoding="utf-8-sig")


print("\n===== PHẦN 7 – BƯỚC 3: ĐỘ CHẮC CHẮN (CONFIDENCE) SO VỚI ACCURACY – CẢM XÚC (TEST) =====")
do_chac_chan_vs_accuracy(bang_cx, "bang20_do_chac_chan_cam_xuc.csv")

print("\n===== PHẦN 7 – BƯỚC 4: ERROR ANALYSIS – HẠNG MỤC (TEST) =====")
bang_hm = dac_diem_cau("hạng mục", "topic", TEN_HANG_MUC)
tom_tat_hm, bang_hm = tom_tat_loi(bang_hm)
print(tom_tat_hm[["số câu", "độ chắc chắn trung bình"]].to_string())
tom_tat_hm.to_csv(THU_MUC / "bang21_loi_hang_muc_test.csv", encoding="utf-8-sig")
for loai in ["chương trình đào tạo -> giảng viên", "khác -> giảng viên"]:
    vd = bang_hm[bang_hm["loai"] == loai].sort_values("độ chắc chắn", ascending=False).head(5)
    print(f"\nVí dụ {loai}:")
    for _, d in vd.iterrows():
        print(f"  [{d['độ chắc chắn']:.2f}] {d['câu']}")
sai_hm = bang_hm[bang_hm["loai"] != "đoán đúng"].drop(columns="loai").assign(**{"nhóm tự xếp loại": ""})
sai_hm.sort_values(["nhãn thật", "nhãn đoán", "độ chắc chắn"], ascending=[True, True, False]).to_csv(
    THU_MUC / "cau_sai_hang_muc_test.csv", index=False, encoding="utf-8-sig")


print("\n===== PHẦN 7 – BƯỚC 5: ĐỘ CHẮC CHẮN (CONFIDENCE) SO VỚI ACCURACY – HẠNG MỤC (TEST) =====")
do_chac_chan_vs_accuracy(bang_hm, "bang22_do_chac_chan_hang_muc.csv")