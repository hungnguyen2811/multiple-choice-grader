# Tạo file đáp án dạng TXT
def create_answer_key(file_path, num_questions=120):
    """
    Tạo file đáp án cho các câu hỏi trắc nghiệm.
    
    Args:
        file_path (str): Đường dẫn tới file TXT cần tạo.
        num_questions (int): Số lượng câu hỏi cần tạo.
    """
    with open(file_path, 'w') as file:
        for i in range(1, num_questions + 1):
            # Tạo một đáp án giả định, ví dụ 'A', 'B', 'C', 'D'
            answer = chr(65 + (i % 4))  # 'A', 'B', 'C', 'D'
            file.write(f"{i} {answer}\n")

# Đặt đường dẫn đến file TXT cần tạo
file_path = 'answer_key.txt'
create_answer_key(file_path)
