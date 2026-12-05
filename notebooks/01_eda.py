from pathlib import Path
from collections import Counter
import re
import sys
import unicodedata
import pandas as pd
import matplotlib.pyplot as plt

# Thêm thư mục gốc vào danh sách tìm kiếm để import được src/
GOC = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(GOC))

from src.du_lieu import doc_du_lieu, RESULTS, TEN_CAM_XUC, TEN_HANG_MUC, KY_HIEU_UIT, KY_HIEU_DAU_CAU, BIEU_TUONG_CAM_XUC

# Cho bảng in ra terminal không bị cắt hay xuống dòng
pd.set_option("display.width", 200)
pd.set_option("display.max_columns", None)

# Đọc dữ liệu, tạo thư mục lưu kết quả EDA
train, val, test = doc_du_lieu()
THU_MUC_EDA = RESULTS / "eda"
THU_MUC_EDA.mkdir(parents=True, exist_ok=True)

print("===== PHẦN 1 – BƯỚC 0: ĐỌC DỮ LIỆU =====")
for ten, df in [("train", train), ("validation", val), ("test", test)]:
    print(f"{ten:<11}: {df.shape[0]:>6} câu, {df.shape[1]} cột")

print("\n===== PHẦN 1 – BƯỚC 1: CẤU TRÚC VÀ Ô TRỐNG =====")
train.info()

# Ô trống (NaN) và câu rỗng ở cả 3 tập
for ten, df in [("train", train), ("validation", val), ("test", test)]:
    so_nan = df.isna().sum().sum()
    so_rong = (df["sentence"].str.strip() == "").sum()
    print(f"{ten:<11}: {so_nan} ô trống, {so_rong} câu rỗng")

# Các mã nhãn xuất hiện ở cả 3 tập (mã lạ sẽ thành NaN khi đổi sang tên)
for ten, df in [("train", train), ("validation", val), ("test", test)]:
    ma_cam_xuc = sorted(df["sentiment"].unique().tolist())
    ma_hang_muc = sorted(df["topic"].unique().tolist())
    print(f"{ten:<11}: mã cảm xúc {ma_cam_xuc}, mã hạng mục {ma_hang_muc}")

print("\n===== PHẦN 1 – BƯỚC 2: PHÂN BỐ NHÃN =====")
cac_tap = {"train": train, "validation": val, "test": test}


def bang_phan_bo(cac_tap, cot, ten_nhan, ten_cot_nhan):
    """Đếm số câu (n) và tỷ lệ (%) của từng nhãn ở cả 3 tập."""
    bang = {}
    for ten, df in cac_tap.items():
        so_cau = df[cot].map(ten_nhan).value_counts()
        bang[f"{ten} n"] = so_cau
        bang[f"{ten} %"] = (so_cau / len(df) * 100).round(1)
    bang = pd.DataFrame(bang).loc[list(ten_nhan.values())]
    return bang.rename_axis(ten_cot_nhan)


def ve_phan_bo(bang, tieu_de, ten_file):
    """Vẽ biểu đồ cột tỷ lệ % của từng nhãn, mỗi tập một màu."""
    cot_phan_tram = ["train %", "validation %", "test %"]
    ax = bang[cot_phan_tram].plot(kind="bar", figsize=(8, 4.5), rot=0)
    ax.set_title(tieu_de)
    ax.set_ylabel("Tỷ lệ (%)")
    ax.set_xlabel("")
    ax.legend(["train", "validation", "test"])
    for nhom_cot in ax.containers:
        ax.bar_label(nhom_cot, fmt="%.1f", fontsize=8)
    plt.tight_layout()
    plt.savefig(THU_MUC_EDA / ten_file, dpi=150)
    plt.close()


phan_bo_cam_xuc = bang_phan_bo(cac_tap, "sentiment", TEN_CAM_XUC, "cảm xúc")
phan_bo_hang_muc = bang_phan_bo(cac_tap, "topic", TEN_HANG_MUC, "hạng mục phản hồi")
print(phan_bo_cam_xuc, "\n")
print(phan_bo_hang_muc)

# Lưu bảng và hình cho báo cáo
phan_bo_cam_xuc.to_csv(THU_MUC_EDA / "bang1_phan_bo_cam_xuc.csv", encoding="utf-8-sig")
phan_bo_hang_muc.to_csv(THU_MUC_EDA / "bang2_phan_bo_hang_muc.csv", encoding="utf-8-sig")
ve_phan_bo(phan_bo_cam_xuc, "Hình 1. Phân bố nhãn cảm xúc", "hinh1_phan_bo_cam_xuc.png")
ve_phan_bo(phan_bo_hang_muc, "Hình 2. Phân bố hạng mục phản hồi", "hinh2_phan_bo_hang_muc.png")

# Mốc so sánh: luôn đoán lớp đông nhất của train
lop_dong_nhat = phan_bo_cam_xuc["train n"].idxmax()
print(f"\nLớp đông nhất trong train: '{lop_dong_nhat}'")
print(f"Luôn đoán '{lop_dong_nhat}' -> accuracy trên test = {phan_bo_cam_xuc.loc[lop_dong_nhat, 'test %']}%")

print("\n===== PHẦN 1 – BƯỚC 3: HẠNG MỤC × CẢM XÚC (TRAIN) =====")
hang_muc = train["topic"].map(TEN_HANG_MUC)
cam_xuc = train["sentiment"].map(TEN_CAM_XUC)

# Bảng chéo: số câu, và tỷ lệ % theo từng hàng (mỗi hạng mục cộng lại 100%)
bang_cheo = pd.crosstab(hang_muc, cam_xuc)
bang_cheo = bang_cheo.loc[list(TEN_HANG_MUC.values()), list(TEN_CAM_XUC.values())]
bang_cheo = bang_cheo.rename_axis(index="hạng mục phản hồi", columns="cảm xúc")
bang_cheo_pt = (bang_cheo.div(bang_cheo.sum(axis=1), axis=0) * 100).round(1)
print(bang_cheo, "\n")
print(bang_cheo_pt)
bang_cheo.to_csv(THU_MUC_EDA / "bang3_hang_muc_x_cam_xuc.csv", encoding="utf-8-sig")

# Hình 3: heatmap tỷ lệ %, mỗi ô ghi kèm số câu
fig, ax = plt.subplots(figsize=(8, 4.5))
anh = ax.imshow(bang_cheo_pt.values, cmap="Blues", vmin=0, vmax=100, aspect="auto")
ax.set_xticks(range(bang_cheo.shape[1]), bang_cheo.columns)
ax.set_yticks(range(bang_cheo.shape[0]), bang_cheo.index)
for i in range(bang_cheo.shape[0]):
    for j in range(bang_cheo.shape[1]):
        phan_tram = bang_cheo_pt.iloc[i, j]
        mau_chu = "white" if phan_tram > 60 else "black"
        ax.text(j, i, f"{phan_tram}%\n({bang_cheo.iloc[i, j]} câu)",
                ha="center", va="center", color=mau_chu, fontsize=9)
ax.set_title("Hình 3. Tỷ lệ cảm xúc trong từng hạng mục (train)")
fig.colorbar(anh, ax=ax, label="Tỷ lệ trong hạng mục (%)")
plt.tight_layout()
plt.savefig(THU_MUC_EDA / "hinh3_hang_muc_x_cam_xuc.png", dpi=150)
plt.close()

print("\n===== PHẦN 1 – BƯỚC 4: ĐỘ DÀI CÂU (TRAIN) =====")
# Đếm số tiếng (âm tiết) mỗi câu, không tính dấu câu
def dem_tieng(cau):
    """Đếm số tiếng trong câu: mỗi cụm chữ/số liền nhau là một tiếng."""
    return len(re.findall(r"\w+", cau))


# Kiểm tra hàm bằng một câu đếm tay được, rồi áp dụng cho cả cột
print("Kiểm tra tay:", dem_tieng("giảng viên dạy rất hay ."), "tiếng (đúng là 5)")
so_tieng = train["sentence"].map(dem_tieng)
print(so_tieng.describe().round(1), "\n")

# Độ dài trung bình và trung vị theo từng cảm xúc
theo_cam_xuc = so_tieng.groupby(cam_xuc).agg(["mean", "median", "max"]).round(1)
theo_cam_xuc = theo_cam_xuc.rename_axis("cảm xúc")
print(theo_cam_xuc.loc[list(TEN_CAM_XUC.values())], "\n")

# Câu ngắn nhất, câu dài nhất, số câu rất ngắn
print("Câu ngắn nhất:", train.loc[so_tieng.idxmin(), "sentence"])
print("Câu dài nhất có", so_tieng.max(), "tiếng")
print("Số câu chỉ có 1-2 tiếng:", (so_tieng <= 2).sum())

# Hình 4: histogram độ dài câu
fig, ax = plt.subplots(figsize=(8, 4.5))
ax.hist(so_tieng.clip(upper=60), bins=60, color="#4C72B0")
trung_vi = so_tieng.median()
ax.axvline(trung_vi, color="red", linestyle="--", label=f"Trung vị = {trung_vi:.0f} tiếng")
ax.set_xlabel("Số tiếng trong câu (câu dài hơn 60 tiếng gộp vào cột 60)")
ax.set_ylabel("Số câu")
ax.set_title("Hình 4. Phân bố độ dài câu phản hồi (train)")
ax.legend()
plt.tight_layout()
plt.savefig(THU_MUC_EDA / "hinh4_do_dai_cau.png", dpi=150)
plt.close()

print("\n===== PHẦN 1 – BƯỚC 5: CÂU TRÙNG VÀ RÒ RỈ DỮ LIỆU =====")


def chuan_hoa_so_sanh(cau):
    """Chỉ giữ các tiếng, bỏ dấu câu và khoảng trắng thừa, để tìm câu gần trùng."""
    return " ".join(re.findall(r"\w+", cau))


# Dòng lặp lại trong từng tập
for ten, df in cac_tap.items():
    so_dong_lap = df["sentence"].duplicated().sum()
    print(f"{ten:<11}: {so_dong_lap} dòng lặp lại một câu đã có trong cùng tập")

# Câu lặp trong train nhưng nhãn khác nhau (nhãn mâu thuẫn)
nhom = train.groupby("sentence").agg(so_lan=("sentiment", "size"),
                                     so_cam_xuc=("sentiment", "nunique"),
                                     so_hang_muc=("topic", "nunique"))
mau_thuan = nhom[(nhom["so_cam_xuc"] > 1) | (nhom["so_hang_muc"] > 1)]
print(f"\nCâu lặp trong train có nhãn mâu thuẫn: {len(mau_thuan)}")
for cau_lap in mau_thuan.index:
    cac_nhan = train.loc[train["sentence"] == cau_lap, ["sentiment", "topic"]]
    print("  -", cau_lap)
    for _, dong in cac_nhan.iterrows():
        print(f"      nhãn: {TEN_CAM_XUC[dong['sentiment']]}, {TEN_HANG_MUC[dong['topic']]}")

# Rò rỉ dữ liệu: câu của validation/test đã có trong train
cau_train = set(train["sentence"])
cau_train_chuan = set(train["sentence"].map(chuan_hoa_so_sanh))
print()
for ten, df in [("validation", val), ("test", test)]:
    giong_het = df["sentence"].isin(cau_train).sum()
    gan_trung = df["sentence"].map(chuan_hoa_so_sanh).isin(cau_train_chuan).sum()
    print(f"{ten:<11}: {giong_het} câu giống hệt train, "
          f"{gan_trung} câu trùng train sau khi bỏ dấu câu ({gan_trung / len(df) * 100:.1f}%)")

# Ví dụ câu test gần trùng train
test_chuan = test["sentence"].map(chuan_hoa_so_sanh)
vi_du = test[test_chuan.isin(cau_train_chuan)].head(3)
print("Ví dụ câu test đã có trong train (sau khi bỏ dấu câu):")
for cau_vd in vi_du["sentence"]:
    print("  -", cau_vd)

print("\n===== PHẦN 1 – BƯỚC 6: KÝ HIỆU ĐẶC BIỆT VÀ KIỂM CHỨNG XỬ LÝ CỦA UIT (TRAIN) =====")
cau_train_list = train["sentence"]

# Mã ẩn danh wzjwz + số (UIT thay cho tên người)
moi_cau_ma = cau_train_list.map(lambda s: re.findall(r"wzjwz\d+", s))
tat_ca_ma = [ma for ds in moi_cau_ma for ma in ds]
print(f"Mã ẩn danh wzjwz: có trong {(moi_cau_ma.map(len) > 0).sum()} câu, "
      f"{len(set(tat_ca_ma))} mã khác nhau, {len(tat_ca_ma)} lần xuất hiện")
print("  5 mã gặp nhiều nhất:", Counter(tat_ca_ma).most_common(5))

# Chữ UIT dùng thay biểu tượng: tách biểu tượng cảm xúc thật và chữ thay dấu câu
dem_ky_hieu = Counter(t for s in cau_train_list for t in re.findall(r"\w+", s) if t in KY_HIEU_UIT)
so_lan_dau_cau = sum(v for k, v in dem_ky_hieu.items() if k in KY_HIEU_DAU_CAU)
co_ky_hieu = cau_train_list.map(lambda s: any(t in BIEU_TUONG_CAM_XUC for t in re.findall(r"\w+", s)))
print(f"Chữ UIT thay biểu tượng: {sum(dem_ky_hieu.values())} lần, trong đó {so_lan_dau_cau} lần thay dấu câu (doubledot, fraction...)")
print(f"Biểu tượng cảm xúc thật: có trong {co_ky_hieu.sum()} câu")
print("  ", dem_ky_hieu.most_common())

# Kiểm chứng những gì UIT nói đã xử lý
so_chu_hoa = (cau_train_list != cau_train_list.map(str.lower)).sum()
so_khong_nfc = (~cau_train_list.map(lambda s: unicodedata.is_normalized("NFC", s))).sum()
dau_cau_dinh = cau_train_list[cau_train_list.map(lambda s: re.search(r"\w[.,!?;]", s) is not None)]
print(f"Câu có chữ in hoa: {so_chu_hoa}")
print(f"Câu chưa chuẩn Unicode NFC: {so_khong_nfc}")
print(f"Câu có dấu câu dính liền chữ: {len(dau_cau_dinh)}, ví dụ: {dau_cau_dinh.head(3).tolist()}")

# Tiếng chỉ có 1 ký tự: ý, ở, ạ, chữ số (dễ bị bộ tách từ mặc định bỏ mất ở Phần 3)
tieng_1_chu = Counter(t for s in cau_train_list for t in re.findall(r"\w+", s) if len(t) == 1)
co_tieng_1_chu = cau_train_list.map(lambda s: any(len(t) == 1 for t in re.findall(r"\w+", s)))
print(f"Câu có tiếng 1 ký tự: {co_tieng_1_chu.sum()}, gặp nhiều nhất: {tieng_1_chu.most_common(8)}")

print("\n===== PHẦN 1 – BƯỚC 7: ĐỌC TẬN MẮT VÀ DANH SÁCH VIỆC CẦN LÀM SẠCH =====")
# 3 câu ngẫu nhiên mỗi cảm xúc (random_state cố định: lần nào chạy cũng ra như nhau)
for ma, ten_cx in TEN_CAM_XUC.items():
    mau = train[train["sentiment"] == ma].sample(3, random_state=42)
    print(f"[{ten_cx}]")
    for _, dong in mau.iterrows():
        print(f"  ({TEN_HANG_MUC[dong['topic']]}) {dong['sentence']}")

# Câu rất ngắn và nhãn của chúng
print("\nVí dụ câu 1-2 tiếng và nhãn:")
for _, dong in train[so_tieng <= 2].sample(10, random_state=42).iterrows():
    print(f"  {dong['sentence']:<22} -> {TEN_CAM_XUC[dong['sentiment']]}")

# Những tiếng gặp nhiều nhất trong train
dem_tieng_train = Counter(t for s in cau_train_list for t in re.findall(r"\w+", s))
print("\n15 tiếng gặp nhiều nhất:", dem_tieng_train.most_common(15))
so_cau_khong = cau_train_list.map(lambda s: "không" in re.findall(r"\w+", s)).sum()
print(f"Số câu có tiếng 'không': {so_cau_khong} ({so_cau_khong / len(train) * 100:.1f}%)")

# Tổng hợp danh sách việc cần làm sạch (đầu vào của Phần 2)
danh_sach = [
    f"1. Gộp {len(set(tat_ca_ma))} mã wzjwz khác nhau ({(moi_cau_ma.map(len) > 0).sum()} câu) về một ký hiệu chung 'wzjwz'.",
    f"2. Giữ các chữ thay biểu tượng cảm xúc ({co_ky_hieu.sum()} câu), vì chúng mang cảm xúc; chữ thay dấu câu (doubledot, fraction...) cũng giữ nguyên.",
    f"3. Giữ tiếng 1 ký tự ({co_tieng_1_chu.sum()} câu) và tiếng 'không' ({so_cau_khong} câu); không bỏ từ phổ biến.",
    f"4. Bỏ khỏi train các dòng của {len(mau_thuan)} câu lặp có nhãn mâu thuẫn.",
    f"5. Tách dấu câu dính liền chữ ({len(dau_cau_dinh)} câu trong train); câu mới nhập vào phải được đưa về dạng giống UIT: chữ thường, Unicode NFC, tách dấu câu, đổi biểu tượng cảm xúc thành chữ.",
    "6. Không bỏ câu theo độ dài (Bước 4); ghi nhận câu rất ngắn là nguồn mơ hồ khi phân tích lỗi.",
]
print("\nDANH SÁCH VIỆC CẦN LÀM SẠCH:")
for dong_ds in danh_sach:
    print(" ", dong_ds)
(THU_MUC_EDA / "danh_sach_lam_sach.txt").write_text("\n".join(danh_sach), encoding="utf-8")