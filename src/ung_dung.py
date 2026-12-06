import pickle
from pathlib import Path

from src.du_lieu import TEN_CAM_XUC, TEN_HANG_MUC
from src.lam_sach import lam_sach_cau

THU_MUC_MO_HINH = Path(__file__).resolve().parent.parent / "models"

# Tên hạng mục khi in kết quả
TEN_HANG_MUC_IN = {"giảng viên": "GIẢNG VIÊN", "chương trình đào tạo": "CHƯƠNG TRÌNH ĐÀO TẠO",
                   "cơ sở vật chất": "CƠ SỞ VẬT CHẤT", "khác": "VẤN ĐỀ KHÁC"}


def luu_mo_hinh(ten_file, vectorizer, mo_hinh):
    """Lưu vectorizer và mô hình đã học vào thư mục models/ (dùng pickle)."""
    THU_MUC_MO_HINH.mkdir(exist_ok=True)
    with open(THU_MUC_MO_HINH / ten_file, "wb") as f:
        pickle.dump({"vectorizer": vectorizer, "mo_hinh": mo_hinh}, f)


def tai_mo_hinh(ten_file):
    """Load vectorizer và mô hình đã lưu. Chỉ load file do nhóm tạo (pickle có thể chạy code lạ)."""
    with open(THU_MUC_MO_HINH / ten_file, "rb") as f:
        goi = pickle.load(f)
    return goi["vectorizer"], goi["mo_hinh"]


def du_doan_cau(cau, cam_xuc, hang_muc):
    """Dự đoán cảm xúc và hạng mục của một câu; cam_xuc, hang_muc = (vectorizer, mô hình)."""
    sach = lam_sach_cau(cau)                          # preprocessing giống dữ liệu train
    ket_qua = {"câu sau làm sạch": sach}
    for nhiem_vu, (vec, mh), ten_lop in [("cảm xúc", cam_xuc, TEN_CAM_XUC), ("hạng mục", hang_muc, TEN_HANG_MUC)]:
        x = vec.transform([sach])                     # chỉ transform, không học lại vocabulary
        xac_suat = mh.predict_proba(x)[0]
        ket_qua[nhiem_vu] = {ten_lop[c]: float(p) for c, p in zip(mh.classes_, xac_suat)}
    # Số unigram, bigram của câu có trong vocabulary (vocabulary của 2 nhiệm vụ giống hệt nhau)
    ket_qua["số feature trong vocabulary"] = cam_xuc[0].transform([sach]).nnz
    return ket_qua


def trinh_bay_ket_qua(ket_qua):
    """Câu kết luận và độ chắc chắn (xác suất của mô hình)."""
    cx = sorted(ket_qua["cảm xúc"].items(), key=lambda t: -t[1])   # xác suất từ cao xuống thấp
    hm = max(ket_qua["hạng mục"].items(), key=lambda t: t[1])
    dong = [f"  Câu sau khi làm sạch: {ket_qua['câu sau làm sạch']}",
            f"  => Đây là phản hồi mang cảm xúc {cx[0][0].upper()}, nói về {TEN_HANG_MUC_IN[hm[0]]}.",
            f"     (độ chắc chắn: {', '.join(f'{ten} {p:.0%}' for ten, p in cx)} | "
            f"{TEN_HANG_MUC_IN[hm[0]].lower()} {hm[1]:.0%})"]
    if ket_qua["số feature trong vocabulary"] == 0:   # vẫn dự đoán, chỉ ghi thêm lưu ý
        dong.append("     Lưu ý: câu không có từ nào trong vocabulary -> kết quả chỉ do bias của mô hình, "
                    "không dựa vào nội dung câu.")
    return "\n".join(dong)