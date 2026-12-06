from pathlib import Path
import sys

# Thêm thư mục chứa file này (Cuoi Ky) vào danh sách tìm kiếm để import được src/
sys.path.insert(0, str(Path(__file__).resolve().parent))

from src.ung_dung import tai_mo_hinh, du_doan_cau, trinh_bay_ket_qua

# Load mô hình đã lưu ở Phần 7 (chạy notebooks/07_phan_tich_loi.py trước)
cam_xuc = tai_mo_hinh("cam_xuc.pkl")
hang_muc = tai_mo_hinh("hang_muc.pkl")

print("PHÂN LOẠI CẢM XÚC TRONG PHẢN HỒI CỦA SINH VIÊN (Softmax Regression – mô hình của nhóm)")
while True:
    try:
        cau = input("\nNhập câu phản hồi (Enter để thoát): ").strip()
    except (EOFError, KeyboardInterrupt):    # Ctrl+Z / Ctrl+C cũng thoát
        break
    if not cau:
        break
    print(trinh_bay_ket_qua(du_doan_cau(cau, cam_xuc, hang_muc)))
print("Kết thúc demo.")