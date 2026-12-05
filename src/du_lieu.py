from pathlib import Path
import pandas as pd

# Đường dẫn của dự án (src/ -> Cuoi Ky/)
GOC = Path(__file__).resolve().parent.parent
DATA_RAW = GOC / "Data" / "Raw"
DATA_PROCESSED = GOC / "Data" / "Processed"
RESULTS = GOC / "results"

# Tên nhãn theo quy ước của UIT-VSFC
TEN_CAM_XUC = {0: "tiêu cực", 1: "trung tính", 2: "tích cực"}
TEN_HANG_MUC = {0: "giảng viên", 1: "chương trình đào tạo",
                 2: "cơ sở vật chất", 3: "khác"}


def doc_du_lieu(thu_muc=DATA_RAW):
    """Đọc 3 tập train, validation, test và trả về 3 DataFrame."""
    train = pd.read_csv(thu_muc / "train.csv", encoding="utf-8-sig")
    val = pd.read_csv(thu_muc / "validation.csv", encoding="utf-8-sig")
    test = pd.read_csv(thu_muc / "test.csv", encoding="utf-8-sig")
    return train, val, test


# Các chữ UIT dùng thay cho biểu tượng cảm xúc và ký hiệu (theo README của bộ dữ liệu)
KY_HIEU_UIT = ["colonsmile", "colonsad", "colonsurprise", "colonlove", "colonsmilesmile",
               "coloncontemn", "colonbigsmile", "coloncc", "colonsmallsmile", "coloncolon",
               "colonlovelove", "colonhihi", "doubledot", "colonsadcolon",
               "colondoublesurprise", "vdotv", "dotdotdot", "fraction", "cshrap"]
# Trong đó, các chữ thay cho dấu câu/ký hiệu (không mang cảm xúc)
KY_HIEU_DAU_CAU = ["doubledot", "fraction", "vdotv", "dotdotdot", "cshrap"]
BIEU_TUONG_CAM_XUC = [t for t in KY_HIEU_UIT if t not in KY_HIEU_DAU_CAU]