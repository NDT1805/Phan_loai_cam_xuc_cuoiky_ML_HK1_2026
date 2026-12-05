import re
import unicodedata

# Biểu tượng gốc -> chữ, theo README của UIT (chuỗi dài đặt trước chuỗi ngắn)
BIEU_TUONG_SANG_CHU = {
    ":'(": "colonsadcolon", ":’(": "colonsadcolon", ':">': "colonlovelove",
    ":)": "colonsmile", ":(": "colonsad", ":d": "colonsmilesmile", ":3": "coloncontemn",
    ":v": "colonbigsmile", ":_": "coloncc", ":p": "colonsmallsmile", ":@": "colondoublesurprise",
    "@@": "colonsurprise", "<3": "colonlove", ">>": "coloncolon", "^^": "colonhihi",
    "v.v": "vdotv", "...": "dotdotdot", "c#": "cshrap", ":": "doubledot", "/": "fraction",
}


def lam_sach_cau(cau):
    """Đưa một câu (của UIT hoặc câu mới gõ vào) về cùng một dạng chuẩn."""
    cau = unicodedata.normalize("NFC", cau).lower()

    # Đổi biểu tượng thành chữ, giống cách UIT đã làm
    for bieu_tuong, chu in BIEU_TUONG_SANG_CHU.items():
        cau = cau.replace(bieu_tuong, f" {chu} ")

    # Gộp mọi mã ẩn danh tên người (wzjwz123) về một ký hiệu
    cau = re.sub(r"wzjwz\d+", "wzjwz", cau)

    # Tách dấu câu dính liền sau chữ: "hành, học" -> "hành , học" (không đụng số thập phân 3.5)
    cau = re.sub(r"(?<=\w)([.,!?;]+)(?=\s|$)", r" \1", cau)

    # Gom khoảng trắng thừa
    return re.sub(r"\s+", " ", cau).strip()