from pathlib import Path
import sys
import pandas as pd

# Đường dẫn tính theo vị trí file
GOC = Path(__file__).resolve().parent.parent
DATA_RAW = GOC / "Data" / "Raw"
RESULTS = GOC / "results"

# Kiểm tra môi trường và kích thước 3 tập
print("Python:", sys.executable)
for ten in ["train", "validation", "test"]:
    df = pd.read_csv(DATA_RAW / f"{ten}.csv", encoding="utf-8-sig")
    print(ten, df.shape)