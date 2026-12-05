from pathlib import Path
import re
import sys
import unicodedata
import pandas as pd

# Thêm thư mục gốc vào danh sách tìm kiếm để import được src/
GOC = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(GOC))

from src.du_lieu import doc_du_lieu, DATA_PROCESSED
from src.lam_sach import lam_sach_cau

pd.set_option("display.width", 200)

print("===== PHẦN 2 – BƯỚC 1: KIỂM TRA HÀM LÀM SẠCH  =====")
cau_nfd = unicodedata.normalize("NFD", "Thầy dạy hay")  # cùng chữ nhưng mã Unicode khác
vi_du_kiem_tra = [
    ("Thầy dạy hay lắm :) nhưng slide hơi dài!!", "thầy dạy hay lắm colonsmile nhưng slide hơi dài !!"),
    ("cô wzjwz208 dạy tốt , thầy wzjwz17 cũng vậy .", "cô wzjwz dạy tốt , thầy wzjwz cũng vậy ."),
    ("buổi nào cũng có thực hành, học lý thuyết", "buổi nào cũng có thực hành , học lý thuyết"),
    ("điểm trung bình 3.5 không cao", "điểm trung bình 3.5 không cao"),
    (cau_nfd, "thầy dạy hay"),
    ("Nhận xét:dạy hay :D", "nhận xét doubledot dạy hay colonsmilesmile"),
    ("góp ý:vui lòng, ưu điểm:phòng mát", "góp ý doubledot vui lòng , ưu điểm doubledot phòng mát"),
    ("điểm:3.5, giờ học: 7:30", "điểm doubledot 3.5 , giờ học doubledot 7 doubledot 30"),
]
for dau_vao, mong_doi in vi_du_kiem_tra:
    ket_qua = lam_sach_cau(dau_vao)
    print(f"{'ĐÚNG' if ket_qua == mong_doi else 'SAI '} | {dau_vao!r} -> {ket_qua!r}")
    assert ket_qua == mong_doi, f"Hàm làm sạch sai: mong đợi {mong_doi!r}"

print("\n===== PHẦN 2 – BƯỚC 2: LÀM SẠCH CẢ 3 TẬP =====")
train, val, test = doc_du_lieu()
cac_tap = {"train": train, "validation": val, "test": test}
cac_tap_sach = {}
for ten, df in cac_tap.items():
    df_sach = df.copy()
    df_sach["sentence"] = df["sentence"].map(lam_sach_cau)
    so_doi = (df_sach["sentence"] != df["sentence"]).sum()
    ma_truoc = len(set(re.findall(r"wzjwz\d+", " ".join(df["sentence"]))))
    ma_sau = len(set(re.findall(r"wzjwz\d*", " ".join(df_sach["sentence"]))))
    print(f"{ten:<11}: {so_doi} câu thay đổi; mã ẩn danh {ma_truoc} loại -> {ma_sau} loại")
    cac_tap_sach[ten] = df_sach

# Ví dụ trước -> sau trong train
doi = train["sentence"] != cac_tap_sach["train"]["sentence"]
print("\nVí dụ câu train trước -> sau khi làm sạch:")
for i in train[doi].index[:4]:
    print(f"  TRƯỚC: {train.at[i, 'sentence']}")
    print(f"  SAU  : {cac_tap_sach['train'].at[i, 'sentence']}")

print("\n===== PHẦN 2 – BƯỚC 3: BỎ CÂU NHÃN MÂU THUẪN (SAU KHI LÀM SẠCH) =====")
train_sach = cac_tap_sach["train"]
nhom = train_sach.groupby("sentence").agg(so_cam_xuc=("sentiment", "nunique"),
                                          so_hang_muc=("topic", "nunique"))
cau_mau_thuan = nhom[(nhom["so_cam_xuc"] > 1) | (nhom["so_hang_muc"] > 1)].index
print(f"Câu có nhãn mâu thuẫn: {len(cau_mau_thuan)}")
for cau in cau_mau_thuan:
    print("  -", cau)
bo = train_sach["sentence"].isin(cau_mau_thuan)
train_sach = train_sach[~bo].reset_index(drop=True)
cac_tap_sach["train"] = train_sach
print(f"Bỏ {bo.sum()} dòng -> train còn {len(train_sach)} câu")

# Kiểm tra lại rò rỉ sau khi làm sạch
cau_train = set(train_sach["sentence"])
for ten in ["validation", "test"]:
    trung = cac_tap_sach[ten]["sentence"].isin(cau_train).sum()
    print(f"{ten:<11}: {trung} câu giống hệt train sau khi làm sạch")

print("\n===== PHẦN 2 – BƯỚC 4: LƯU VÀ ĐỌC LẠI ĐỂ KIỂM TRA =====")
DATA_PROCESSED.mkdir(parents=True, exist_ok=True)
for ten, df in cac_tap_sach.items():
    df.to_csv(DATA_PROCESSED / f"{ten}.csv", index=False, encoding="utf-8-sig")
train_doc, val_doc, test_doc = doc_du_lieu(DATA_PROCESSED)
for ten, df_doc in [("train", train_doc), ("validation", val_doc), ("test", test_doc)]:
    khop = df_doc.equals(cac_tap_sach[ten])
    print(f"{ten:<11}: {df_doc.shape[0]:>6} câu, đọc lại {'khớp' if khop else 'KHÔNG khớp'}")