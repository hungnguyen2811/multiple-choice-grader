import gradio as gr
from grader import MultipleChoiceGrading
import matplotlib.pyplot as plt
import io
import cv2
import tempfile
import os
from PIL import Image
import numpy as np

def grade_exam(pdf_file, answer_key_file):
    try:
        # Tạo các tệp tạm thời để lưu nội dung đã tải lên
        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as temp_pdf:
            if isinstance(pdf_file, str):  # Nếu là đường dẫn tệp
                with open(pdf_file, 'rb') as f:
                    temp_pdf.write(f.read())
            else:  # Nếu là đối tượng dạng tệp
                temp_pdf.write(pdf_file)
            temp_pdf_path = temp_pdf.name

        with tempfile.NamedTemporaryFile(delete=False, suffix=".txt") as temp_txt:
            if isinstance(answer_key_file, str):  # Nếu là đường dẫn tệp
                with open(answer_key_file, 'rb') as f:
                    temp_txt.write(f.read())
            else:  # Nếu là đối tượng dạng tệp
                temp_txt.write(answer_key_file)
            temp_txt_path = temp_txt.name

        # Tạo một đối tượng MultipleChoiceGrading
        grader = MultipleChoiceGrading(pdf_file_path=temp_pdf_path, answer_key_path=temp_txt_path)
        
        # Chạy quy trình chấm điểm
        sbd, mdt, score, annotated_image = grader.pipeline()
        
        # Chuyển đổi ảnh đã chú thích sang định dạng RGB để hiển thị
        annotated_image_rgb = cv2.cvtColor(annotated_image, cv2.COLOR_BGR2RGB)
        
        # Chuyển mảng numpy sang ảnh PIL
        pil_image = Image.fromarray(annotated_image_rgb)
        
        # Xóa các tệp tạm thời
        os.unlink(temp_pdf_path)
        os.unlink(temp_txt_path)

        return sbd, mdt, f"{score:.2f}", pil_image

    except Exception as e:
        return str(e), str(e), str(e), None

# Tạo giao diện Gradio
iface = gr.Interface(
    fn=grade_exam,
    inputs=[
        gr.File(label="Tải lên Phiếu trả lời dạng PDF"),
        gr.File(label="Tải lên Đáp án dạng TXT")
    ],
    outputs=[
        gr.Textbox(label="Số báo danh"),
        gr.Textbox(label="Mã đề thi"),
        gr.Textbox(label="Điểm số"),
        gr.Image(label="Phiếu trả lời đã chú thích")
    ],
    title="Chấm điểm Trắc nghiệm",
    description="Tải lên file PDF của phiếu trả lời và file TXT của đáp án để chấm điểm bài thi."
)

# Khởi chạy ứng dụng Gradio
if __name__ == "__main__":
    iface.launch()
