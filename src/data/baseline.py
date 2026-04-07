import json
import os
import re
import zipfile
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

BASE_DIR = os.path.dirname(os.path.abspath(__file__))


def load_corpus(corpus_file=os.path.join(BASE_DIR, "dataset.json")):
    """Đọc dữ liệu kiến thức (knowledge base) từ file JSON."""
    documents = []
    try:
        with open(corpus_file, 'r', encoding='utf-8') as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    doc = json.loads(line)
                except json.JSONDecodeError:
                    continue
                # Ghép title và content làm nội dung để tìm kiếm
                text = f"{doc.get('title', '')} {doc.get('content', '')}"
                documents.append(text)
    except FileNotFoundError:
        print(f"Lỗi: Không tìm thấy file {corpus_file}. Vui lòng kiểm tra lại!")
    return documents

def make_submission(
    test_file=os.path.join(BASE_DIR, "questions.json"),
    corpus_file=os.path.join(BASE_DIR, "dataset.json"),
    output_file=os.path.join(BASE_DIR, "submission.json"),
    zip_file=os.path.join(BASE_DIR, "submission.zip"),
):
    # 1. Tải ngân hàng dữ liệu (Corpus)
    documents = load_corpus(corpus_file)
    if not documents:
        return
        
    print(f"Đã tải {len(documents)} tài liệu từ tập corpus...")
    
    # 2. Xây dựng index tìm kiếm bằng TF-IDF
    vectorizer = TfidfVectorizer()
    doc_vectors = vectorizer.fit_transform(documents)

    # 3. Đọc dữ liệu câu hỏi từ file đề thi
    try:
        with open(test_file, 'r', encoding='utf-8') as f:
            test_data = json.load(f)
    except FileNotFoundError:
        print(f"Lỗi: Không tìm thấy file {test_file}.")
        return

    submissions = []
    valid_choices = ["A", "B", "C", "D"]

    print("Bắt đầu truy xuất và dự đoán đáp án...")
    # 4. Xử lý từng câu hỏi
    for item in test_data:
        question_id = item.get("id")
        question_text = item.get("question", "")
        
        # BƯỚC 4.1: TRUY XUẤT TÀI LIỆU (Retrieval)
        # Vector hóa câu hỏi và tìm document có độ tương đồng Cosine cao nhất
        query_vector = vectorizer.transform([question_text])
        similarities = cosine_similarity(query_vector, doc_vectors).flatten()
        
        # Lấy ra tài liệu có độ liên quan cao nhất
        top_doc_index = similarities.argmax()
        best_doc_text = documents[top_doc_index].lower()

        # BƯỚC 4.2: CHỌN ĐÁP ÁN (Reader / QA)
        # So sánh các phương án A, B, C, D với nội dung tài liệu vừa tìm được
        best_choice = "A"
        max_overlap_score = -1
        
        for choice_key in valid_choices:
            choice_text = item.get(choice_key, "").lower()
            
            # Tách từ (tokenize) phương án thành tập từ vựng
            choice_words = set(re.findall(r'\w+', choice_text))
            
            if not choice_words:
                continue
                
            # Đếm số từ vựng của phương án xuất hiện trong tài liệu (overlap)
            overlap = sum(1 for word in choice_words if word in best_doc_text)
            
            # Tính điểm (tỷ lệ từ vựng trùng lặp)
            score = overlap / len(choice_words)
            
            if score > max_overlap_score:
                max_overlap_score = score
                best_choice = choice_key
        
        # Cập nhật dự đoán vào danh sách nộp bài
        submissions.append({
            "id": question_id,
            "answer": best_choice
        })

    # 5. Ghi kết quả submit ra file JSON
    with open(output_file, 'w', encoding='utf-8') as f:
        # indent=2 giúp file json dễ đọc
        json.dump(submissions, f, ensure_ascii=False, indent=2)
        
    # 6. Đóng gói thành file ZIP để nén đáp án
    with zipfile.ZipFile(zip_file, 'w', zipfile.ZIP_DEFLATED) as zipf:
        zipf.write(output_file)
        
    print(f"Đã xử lý xong {len(submissions)} đề thi.")
    print(f"File kết quả đã được lưu tại: {output_file}")
    print(f"File nộp bài ZIP đã sẵn sàng tại: {zip_file}")

if __name__ == "__main__":
    make_submission()
