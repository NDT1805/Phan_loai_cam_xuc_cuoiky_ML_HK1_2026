
# Phân loại cảm xúc trong phản hồi của sinh viên

Đồ án cuối kỳ môn Học máy (COMP1712), HK2 năm 2026 – Trường Đại học Sư phạm TP.HCM.
Giảng viên hướng dẫn: TS. Ngô Quốc Việt.
Nhóm thực hiện: Nguyễn Đức Trọng, Văn Thành Nam.

## Bài toán

Mỗi câu phản hồi của sinh viên được phân loại theo hai nhiệm vụ:
- **Cảm xúc:** tiêu cực, trung tính, tích cực.
- **Hạng mục:** giảng viên, chương trình đào tạo, cơ sở vật chất, khác.

Nhóm tự cài đặt **Naive Bayes** và **Softmax Regression** (mô hình chính), so sánh với 6 mô hình của scikit-learn, xử lý mất cân bằng lớp và dùng macro-F1 làm thước đo chính.

## Dữ liệu

Bộ dữ liệu **UIT-VSFC** (Vietnamese Students' Feedback Corpus), 16.175 câu đã gán nhãn:
- Hugging Face: https://huggingface.co/datasets/uitnlp/vietnamese_students_feedback
- Bài báo gốc: K. V. Nguyen và cộng sự, "UIT-VSFC: Vietnamese Students' Feedback Corpus for Sentiment Analysis", KSE 2018.

Dữ liệu thuộc về nhóm tác giả UIT và nhóm chỉ được dùng cho mục đích học tập, nghiên cứu.

## Cấu trúc thư mục

```
Data/        Raw (dữ liệu gốc, không chỉnh sửa) và Processed (sau khi làm sạch)
src/         Hàm dùng chung: đọc dữ liệu, làm sạch, biểu diễn, Naive Bayes, Softmax, ứng dụng
notebooks/   Các bước thực hiện của đồ án của đồ án
results/     Bảng và hình kết quả
models/      Mô hình đã huấn luyện (cam_xuc.pkl, hang_muc.pkl)
demo.py      Chương trình minh họa
```

## Cài đặt (Windows PowerShell)

```
python -m venv .venv
.venv\Scripts\activate
python -m pip install -r requirements.txt
```

## Chạy lại toàn bộ

Chạy lần lượt từ thư mục gốc của dự án:

```
python notebooks/01_eda.py
python notebooks/02_lam_sach.py
python notebooks/03_naive_bayes.py
python notebooks/04_softmax.py
python notebooks/05_mo_hinh_thu_vien.py
python notebooks/06_kiem_tra.py
python notebooks/07_phan_tich_loi.py
```

Bước 07 tạo lại hai file trong `models/` mà demo sử dụng.

## Chạy demo

```
python demo.py
```

Gõ một câu phản hồi, ví dụ `Thầy dạy rất nhiệt tình và dễ hiểu :)`, chương trình in ra cảm xúc, hạng mục và xác suất mô hình đưa ra. Câu không có từ nào trong vocabulary vẫn được dự đoán, kèm một dòng lưu ý.

## Kết quả chính (tập test, 3.166 câu)

| Nhiệm vụ | Mô hình | Accuracy | Macro-F1 |
|---|---|---|---|
| Cảm xúc | Softmax (nhóm xây dựng dựa vào bộ dữ liệu UIT) | 0,881 | 0,740 |
| Cảm xúc | SVM | 0,892 | 0,733 |
| Cảm xúc | Naive Bayes (tự cài đặt) | 0,852 | 0,683 |
| Hạng mục | Softmax (nhóm xây dựng dựa vào bộ dữ liệu UIT) | 0,864 | 0,744 |
| Hạng mục | SVM | 0,857 | 0,752 |
| Hạng mục | Naive Bayes (tự cài đặt) | 0,811 | 0,694 |
