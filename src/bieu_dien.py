from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer

# Mỗi "từ" là một cụm chữ/số liền nhau, kể cả tiếng 1 ký tự (ý, ở, ạ, 2)
MAU_TACH_TU = r"(?u)\b\w+\b"


def tao_bo_dem(loai="dem", ngram=(1, 2), min_df=2, nhi_phan=False):
    """Tạo bộ biến câu thành vector: 'dem' = Bag-of-Words (đếm), 'tfidf' = TF-IDF."""
    if loai not in ("dem", "tfidf"):
        raise ValueError(f"loai phải là 'dem' hoặc 'tfidf', không phải {loai!r}")
    if loai == "dem":
        return CountVectorizer(token_pattern=MAU_TACH_TU, ngram_range=ngram,
                               min_df=min_df, binary=nhi_phan)
    return TfidfVectorizer(token_pattern=MAU_TACH_TU, ngram_range=ngram, min_df=min_df)