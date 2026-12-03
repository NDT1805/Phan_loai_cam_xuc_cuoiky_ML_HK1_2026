from pathlib import Path
import re
import sys
import pandas as pd
import matplotlib.pyplot as plt

# Thêm thư mục gốc vào danh sách tìm kiếm để import được src/
GOC = Path(__file__).resolve().parent.parent
sys.path.append(str(GOC))

from src.du_lieu import doc_du_lieu, RESULTS, TEN_CAM_XUC, TEN_HANG_MUC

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

# Các mã nhãn xuất hiện trong train
print("Mã cảm xúc  :", sorted(train["sentiment"].unique().tolist()))
print("Mã hạng mục phản hồi:", sorted(train["topic"].unique().tolist()))

print("\n===== PHẦN 1 – BƯỚC 2: PHÂN BỐ NHÃN =====")
cac_tap = {"train": train, "validation": val, "test": test}


def bang_phan_bo(cot, ten_nhan, ten_cot_nhan):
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


phan_bo_cam_xuc = bang_phan_bo("sentiment", TEN_CAM_XUC, "cảm xúc")
phan_bo_hang_muc = bang_phan_bo("topic", TEN_HANG_MUC, "hạng mục phản hồi")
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