import cv2
import numpy as np
import matplotlib.pyplot as plt
from pdf2image import convert_from_path
import os

class MultipleChoiceGrading:
    def __init__(self, pdf_file_path, answer_key_path):
        """
        Khởi tạo lớp chấm điểm trắc nghiệm với file ảnh PDF và file đáp án dạng TXT.
        
        Args:
            pdf_file_path (str): Đường dẫn tới file PDF chứa phiếu trả lời của học sinh.
            answer_key_path (str, optional): Đường dẫn tới file TXT chứa đáp án đúng.
        """
        self.pdf_file_path = pdf_file_path
        self.answer_key_path = answer_key_path
        self.student_answers = None
        self.correct_answers = self.load_answer_key() if answer_key_path else None

    def get_image_dimensions(self, denoised_image):
        """
        Tính kích thước của ảnh denoised_image.
        
        Args:
            denoised_image (ndarray): Ảnh sau khi loại bỏ nhiễu.
        
        Returns:
            dimensions (tuple): Kích thước của ảnh dưới dạng (chiều cao, chiều rộng).
        """
        height, width = denoised_image.shape
        return height, width
    
    def load_answer_key(self):
        """
        Đọc file đáp án và chuyển đổi nó thành một dictionary.
        
        Returns:
            answers_dict (dict): Dictionary chứa số câu và đáp án.
        """
        answers_dict = {}
        if self.answer_key_path:
            with open(self.answer_key_path, 'r') as file:
                for line in file:
                    parts = line.strip().split()
                    if len(parts) == 2:
                        question_number, answer = parts
                        answers_dict[int(question_number)] = answer
        return answers_dict

    def load_pdf(self):
        """
        Chuyển file PDF sang định dạng ảnh (PNG) để xử lý tiếp và lưu ảnh với tên giống tên file PDF.
        
        Returns:
            image_path (str): Đường dẫn của ảnh được chuyển đổi từ PDF.
        """
        # Tạo tên file ảnh từ tên file PDF
        base_name = os.path.splitext(self.pdf_file_path)[0]
        image_path = f"{base_name}.png"

        # Chuyển đổi file PDF sang ảnh (lấy trang đầu tiên)
        image = convert_from_path(self.pdf_file_path, first_page=0, last_page=1)[0]

        # Lưu ảnh thành file PNG
        image.save(image_path, "PNG")
        
        return image_path

    def preprocess_image(self, image_path):
        """
        Tiền xử lý ảnh: loại bỏ nhiễu và chuyển sang ảnh xám, giữ nguyên ảnh gốc là màu.
        
        Args:
            image_path (str): Đường dẫn đến file ảnh.
        
        Returns:
            denoised_image (ndarray): Ảnh sau khi chuyển sang ảnh xám và loại bỏ nhiễu.
            original_image (ndarray): Ảnh màu gốc.
        """
        # Đọc ảnh từ file
        original_image = cv2.imread(image_path)

        # Tạo một bản sao của ảnh để chuyển sang ảnh xám
        gray_image = cv2.cvtColor(original_image.copy(), cv2.COLOR_BGR2GRAY)

        # Loại bỏ nhiễu bằng bộ lọc Gaussian Blur
        denoised_image = cv2.GaussianBlur(gray_image, (5, 5), 0)

        denoised_image = cv2.resize(denoised_image, (1525, 2200))
        original_image = cv2.resize(original_image, (1525, 2200))
        
        return denoised_image, original_image

    def visualize_image(self, image, title="Image"):
        """
        Hiển thị ảnh với tiêu đề (title) bằng matplotlib.
        
        Args:
            image (ndarray): Ảnh cần hiển thị.
            title (str): Tiêu đề hiển thị trên ảnh.
        """
        plt.figure(figsize=(10, 8))
        plt.imshow(image, cmap='gray' if len(image.shape) == 2 else None)  # Chọn chế độ hiển thị phù hợp
        plt.title(title)
        plt.axis('off')  # Ẩn các trục
        plt.show()

    def check_selected(self, box, threshold):
        """
        Kiểm tra xem box có được tô hay không dựa trên số lượng pixel có giá trị xám nhỏ hơn ngưỡng threshold.
        
        Args:
            box (ndarray): Một phần của ảnh xám (ảnh con) đại diện cho 1 ô trắc nghiệm.
            threshold (int): Ngưỡng để kiểm tra giá trị độ xám của pixel.
        
        Returns:
            bool: True nếu số lượng pixel có giá trị xám nhỏ hơn threshold lớn hơn 300, ngược lại False.
        """
        # Đếm số lượng pixel có giá trị xám nhỏ hơn threshold
        num_dark_pixels = np.sum(box < threshold)
        
        # Kiểm tra nếu số lượng pixel lớn hơn 300
        return num_dark_pixels > 300

    def get_sbd(self, image, threshold=128):
        """
        Trích xuất số báo danh từ ảnh xám dựa trên box tọa độ cho trước.
        
        Args:
            image (ndarray): Ảnh xám đã qua tiền xử lý.
            threshold (int): Ngưỡng giá trị độ xám để kiểm tra ô có được tô hay không.
        
        Returns:
            sbd (str): Số báo danh được trích xuất.
        """
        # Tọa độ của box chứa số báo danh [225:675, 1164:1350]
        box_sbd = image[225:675, 1164:1350]
        
        # Kích thước của mỗi ô nhỏ trong box số báo danh
        box_height, box_width = box_sbd.shape
        num_columns = 6  # 6 cột tượng trưng cho 6 số của SBD
        num_rows = 10    # 10 hàng tương ứng với các số từ 0 đến 9
        
        # Tính chiều cao và chiều rộng của mỗi ô
        cell_height = box_height // num_rows
        cell_width = box_width // num_columns
        
        # Lưu kết quả số báo danh
        sbd = ""
        
        # Duyệt qua từng cột (mỗi cột đại diện cho một chữ số trong SBD)
        for col in range(num_columns):
            detected_digit = None
            count_selected = 0
            
            # Duyệt qua từng hàng (mỗi hàng đại diện cho một số từ 0 đến 9)
            for row in range(num_rows):
                # Cắt một ô nhỏ ra khỏi box_sbd
                box_cell = box_sbd[row * cell_height:(row + 1) * cell_height,
                                col * cell_width:(col + 1) * cell_width]
                
                # Kiểm tra xem ô đó có được tô hay không
                if self.check_selected(box_cell, threshold):
                    count_selected += 1
                    detected_digit = row
            
            # Nếu có một hoặc nhiều ô được tô trong một cột
            if count_selected == 1:
                sbd += str(detected_digit)  # Thêm số vào số báo danh
            else:
                sbd += "?"  # Nếu có nhiều hơn một ô được tô, đánh dấu là "?"
        
        return sbd

    def get_mdt(self, image, threshold=160):
        """
        Trích xuất mã đề thi từ ảnh xám dựa trên box tọa độ cho trước.
        
        Args:
            image (ndarray): Ảnh xám đã qua tiền xử lý.
            threshold (int): Ngưỡng giá trị độ xám để kiểm tra ô có được tô hay không.
        
        Returns:
            mdt (str): Mã đề thi được trích xuất.
        """
        # Tọa độ của box chứa mã đề thi [225:675, 1407:1500]
        box_mdt = image[225:675, 1407:1500]
        
        # Kích thước của mỗi ô nhỏ trong box mã đề thi
        box_height, box_width = box_mdt.shape
        num_columns = 3  # 3 cột tượng trưng cho 3 số của mã đề thi
        num_rows = 10    # 10 hàng tương ứng với các số từ 0 đến 9
        
        # Tính chiều cao và chiều rộng của mỗi ô
        cell_height = box_height // num_rows
        cell_width = box_width // num_columns
        
        # Lưu kết quả mã đề thi
        mdt = ""
        
        # Duyệt qua từng cột (mỗi cột đại diện cho một số trong mã đề thi)
        for col in range(num_columns):
            detected_digit = None
            count_selected = 0
            
            # Duyệt qua từng hàng (mỗi hàng đại diện cho một số từ 0 đến 9)
            for row in range(num_rows):
                # Cắt một ô nhỏ ra khỏi box_mdt
                box_cell = box_mdt[row * cell_height:(row + 1) * cell_height,
                                col * cell_width:(col + 1) * cell_width]
                
                # Kiểm tra xem ô đó có được tô hay không
                if self.check_selected(box_cell, threshold):
                    count_selected += 1
                    detected_digit = row  # Giả sử hàng tương ứng với số

            # Nếu có một hoặc nhiều ô được tô trong một cột
            if count_selected == 1:
                mdt += str(detected_digit)  # Thêm số vào mã đề thi
            else:
                mdt += "?"  # Nếu có nhiều hơn một ô được tô hoặc không có ô nào được tô, đánh dấu là "?"
        
        return mdt

    def get_largest_contours(self, image, min_area=1000, top_n=4, canny_threshold1=100, canny_threshold2=200):
        """
        Lấy ra các contour có diện tích lớn nhất từ ảnh, sử dụng Canny để phát hiện cạnh và sắp xếp từ trái sang phải.

        Args:
            image (ndarray): Ảnh gốc đã qua tiền xử lý (ảnh xám).
            min_area (int): Diện tích nhỏ nhất của một contour để được chọn.
            top_n (int): Số lượng contour lớn nhất cần lấy (sắp xếp theo diện tích giảm dần).
            canny_threshold1 (int): Ngưỡng dưới cho bộ lọc Canny.
            canny_threshold2 (int): Ngưỡng trên cho bộ lọc Canny.

        Returns:
            list: Danh sách các bounding box của các contour lớn nhất (dạng [x, y, w, h]), đã được sắp xếp từ trái sang phải.
        """
        # Áp dụng bộ lọc Canny để phát hiện cạnh
        edges = cv2.Canny(image, canny_threshold1, canny_threshold2)

        # Tìm các contour trong ảnh sau khi dùng Canny
        contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        # Lọc các contour có diện tích lớn hơn ngưỡng min_area
        filtered_contours = [cnt for cnt in contours if cv2.contourArea(cnt) > min_area]
        
        # Sắp xếp các contour theo diện tích giảm dần
        sorted_contours = sorted(filtered_contours, key=cv2.contourArea, reverse=True)
        
        # Lấy top_n contour lớn nhất
        largest_contours = sorted_contours[:top_n]
        
        # Lấy các bounding box từ các contour lớn nhất
        boxes = [cv2.boundingRect(cnt) for cnt in largest_contours]
        
        # Sắp xếp các bounding box từ trái sang phải
        boxes_sorted_left_to_right = sorted(boxes, key=lambda box: box[0])
        
        return boxes_sorted_left_to_right

    def split_and_sort_boxes(self, large_boxes, num_rows=6):
        small_boxes = []

        for box in large_boxes:
            x, y, w, h = box
            cell_height = h // num_rows

            # Chia box lớn thành các box nhỏ theo chiều dọc
            for row in range(num_rows):
                small_box_y = y + row * cell_height
                small_box_height = cell_height if row < num_rows - 1 else h - (cell_height * (num_rows - 1))
                small_box = (x, small_box_y, w, small_box_height)
                small_boxes.append(small_box)

        # Sắp xếp các box nhỏ theo thứ tự từ trên xuống dưới, sau đó từ trái sang phải
        sorted_small_boxes = sorted(small_boxes, key=lambda b: (b[0], b[1]))

        return sorted_small_boxes

    def resize_boxes(self, boxes, delta_left=-45, delta_right=-3, delta_top=-15, delta_bottom=-15):
        """
        Thay đổi kích thước của các bounding box bằng cách điều chỉnh tọa độ của từng cạnh.

        Args:
            boxes (list): Danh sách các bounding box (x, y, w, h) cần được thay đổi kích thước.
            delta_left (int): Số lượng pixel để thay đổi kích thước từ cạnh trái (cộng hoặc trừ).
            delta_right (int): Số lượng pixel để thay đổi kích thước từ cạnh phải (cộng hoặc trừ).
            delta_top (int): Số lượng pixel để thay đổi kích thước từ cạnh trên (cộng hoặc trừ).
            delta_bottom (int): Số lượng pixel để thay đổi kích thước từ cạnh dưới (cộng hoặc trừ).

        Returns:
            resized_boxes (list): Danh sách các bounding box đã được thay đổi kích thước.
        """
        resized_boxes = []

        for (x, y, w, h) in boxes:
            # Tính toán kích thước mới của box
            new_x = x - delta_left
            new_y = y - delta_top
            new_w = w + delta_left + delta_right
            new_h = h + delta_top + delta_bottom

            # Đảm bảo kích thước không âm
            new_w = max(new_w, 1)
            new_h = max(new_h, 1)

            resized_boxes.append((new_x, new_y, new_w, new_h))

        return resized_boxes

    def split_boxes(self, boxes, num_splits_x=4, num_splits_y=5):
        """
        Chia các bounding box thành các box nhỏ hơn bằng cách cắt theo chiều ngang và chiều dọc.
        
        Args:
            boxes (list): Danh sách các bounding box (x, y, w, h) cần được chia nhỏ.
            num_splits_x (int): Số lượng phần chia theo chiều ngang.
            num_splits_y (int): Số lượng phần chia theo chiều dọc.
        
        Returns:
            split_boxes (list): Danh sách các bounding box đã được chia nhỏ, sắp xếp theo quy luật từ hàng trên xuống dưới rồi từ cột trái sang phải.
        """
        split_boxes = []

        for (x, y, w, h) in boxes:
            # Tính toán kích thước của từng box nhỏ
            width_split = w / num_splits_x
            height_split = h / num_splits_y

            # Tạo danh sách các box nhỏ
            for j in range(num_splits_y):  # Chia theo chiều dọc trước
                for i in range(num_splits_x):  # Sau đó chia theo chiều ngang
                    # Tính toán tọa độ của box nhỏ
                    new_x = x + i * width_split
                    new_y = y + j * height_split
                    new_w = width_split
                    new_h = height_split

                    split_boxes.append((new_x, new_y, new_w, new_h))

        # Các box nhỏ đã được sắp xếp theo hàng trước rồi mới đến cột
        return split_boxes

    def get_answer(self, boxes, denoised_image, threshold=160):
        """
        Trích xuất đáp án từ các bounding box chứa các ô đáp án.

        Args:
            boxes (list): Danh sách các bounding box (x, y, w, h) chứa các ô đáp án.
            denoised_image (numpy.ndarray): Ảnh đã được xử lý trước (đã loại bỏ nhiễu).
            threshold (int): Ngưỡng giá trị độ xám để kiểm tra ô có được tô hay không.

        Returns:
            dict: Dictionary chứa số câu và đáp án được chọn của từng câu.
        """
        answers_dict = {}
        num_choices = 4

        for question_idx in range(0, len(boxes), num_choices):
            current_boxes = boxes[question_idx:question_idx + num_choices]
            chosen_answers = []

            for choice_idx, box in enumerate(current_boxes):
                x, y, w, h = map(int, box)  # Đảm bảo tất cả giá trị là số nguyên

                # Lấy toàn bộ box_cell
                box_cell = denoised_image[y:y+h, x:x+w]

                if self.check_selected(box_cell, threshold):
                    chosen_answers.append(chr(ord('A') + choice_idx))

            # Xác định đáp án cho câu hỏi hiện tại
            if len(chosen_answers) == 1:
                chosen_answer = chosen_answers[0]
            elif len(chosen_answers) > 1:
                chosen_answer = "nhieu"
            else:
                chosen_answer = "khong"

            answers_dict[question_idx // num_choices + 1] = chosen_answer

        return answers_dict

    def draw_and_annotate_boxes(self, image, boxes):
        """
        Vẽ các bounding box và đánh số thứ tự lên ảnh.
        
        Args:
            image (ndarray): Ảnh gốc nơi các bounding box sẽ được vẽ lên.
            boxes (list): Danh sách các bounding box (x, y, w, h) cần được vẽ.
        
        Returns:
            annotated_image (ndarray): Ảnh đã được vẽ bounding box và số thứ tự.
        """
        # Sao chép ảnh để không làm thay đổi ảnh gốc
        annotated_image = image.copy()

        # Duyệt qua các box và đánh số chúng
        for idx, (x, y, w, h) in enumerate(boxes):
            # Làm tròn tọa độ và kích thước về số nguyên
            x, y, w, h = int(round(x)), int(round(y)), int(round(w)), int(round(h))

            # Vẽ bounding box
            cv2.rectangle(annotated_image, (x, y), (x + w, y + h), (0, 255, 0), 2)
            
            # Đánh số thứ tự cho box
            text = f"{idx + 1}"
            cv2.putText(annotated_image, text, (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)

        # Trả về ảnh đã được vẽ các bounding box
        return annotated_image

    def process_image(self):
        image_path = self.load_pdf()
        denoised_image, original_image = self.preprocess_image(image_path)
        largest_boxes = self.get_largest_contours(denoised_image)
        sorted_small_boxes = self.split_and_sort_boxes(largest_boxes)
        resized_boxes = self.resize_boxes(sorted_small_boxes)
        splitted_boxes = self.split_boxes(resized_boxes)
        annotated_image = self.draw_and_annotate_boxes(original_image, splitted_boxes)
        
        return annotated_image

    def map_answers(self, key_dict, answer_dict):
        total_questions = 120
        correct_answers = 0
        
        # Duyệt qua tất cả các câu hỏi (120 câu hỏi)
        for question_id in range(1, total_questions + 1):
            # Lấy đáp án đúng từ key_dict
            correct_answer = key_dict.get(question_id, None)
            # Lấy đáp án đã chọn từ answer_dict
            selected_answer = answer_dict.get(question_id, None)
            
            # So sánh đáp án đúng và đáp án đã chọn
            if selected_answer == correct_answer:
                correct_answers += 1  # Tăng số câu đúng nếu đáp án đúng
        
        # Chuyển đổi điểm số sang thang điểm 10
        score = (correct_answers / total_questions) * 10
        
        return score

    def annotate_answers(self, image, boxes, answer_dict, key_dict):
        annotated_image = image.copy()
        color_correct = (0, 255, 0)  # Màu xanh lá cho đáp án đúng
        color_incorrect = (0, 0, 255)  # Màu đỏ cho đáp án sai

        for question_id, box_group in enumerate(zip(*[iter(boxes)]*4), 1):
            selected_answer = answer_dict.get(question_id, None)
            correct_answer = key_dict.get(question_id, None)

            if selected_answer and selected_answer != "khong":
                for choice_idx, (choice, box) in enumerate(zip(['A', 'B', 'C', 'D'], box_group)):
                    if choice == selected_answer:
                        x, y, w, h = map(int, box)
                        center_x = x + w // 2
                        center_y = y + h // 2

                        # Xác định màu cho vòng tròn
                        color = color_correct if selected_answer == correct_answer else color_incorrect

                        # Vẽ vòng tròn với bán kính lớn hơn
                        radius = min(w, h) // 2 - 2  # Điều chỉnh bán kính nếu cần
                        cv2.circle(annotated_image, (center_x, center_y), radius, color, 2)

                        # Vẽ chữ cái đáp án để dễ nhìn
                        font = cv2.FONT_HERSHEY_SIMPLEX
                        font_scale = 0.5
                        font_thickness = 1
                        text_size = cv2.getTextSize(choice, font, font_scale, font_thickness)[0]
                        text_x = center_x - text_size[0] // 2
                        text_y = center_y + text_size[1] // 2
                        cv2.putText(annotated_image, choice, (text_x, text_y), font, font_scale, color, font_thickness)
                        break  # Chỉ khoanh một đáp án được chọn

        return annotated_image

    def pipeline(self):
        key_dict = self.load_answer_key()  # Đọc đáp án đúng từ file
        image_path = self.load_pdf()        # Đọc ảnh từ PDF
        denoised_image, original_image = self.preprocess_image(image_path)  # Tiền xử lý ảnh
        sbd = self.get_sbd(denoised_image)  # Nhận diện số báo danh
        mdt = self.get_mdt(denoised_image)  # Nhận diện mã đề thi
        
        # Nhận diện các vùng đáp án trong ảnh
        largest_contours = self.get_largest_contours(denoised_image)
        sorted_small_boxes = self.split_and_sort_boxes(largest_contours)
        resized_boxes = self.resize_boxes(sorted_small_boxes)
        splitted_boxes = self.split_boxes(resized_boxes)
        answer_dict = self.get_answer(splitted_boxes, denoised_image)
        # print(answer_dict)
        # Tính điểm số dựa trên đáp án đã chọn và đáp án đúng, tính theo thang điểm 10
        print(self.get_image_dimensions(denoised_image))
        score = self.map_answers(key_dict, answer_dict)
        
        # Vẽ vòng tròn vào các đáp án trong ảnh gốc
        annotated_image = self.annotate_answers(original_image, splitted_boxes, answer_dict, key_dict)
        
        return sbd, mdt, score, annotated_image


    
# # Sử dụng lớp để tiền xử lý file PDF và visualize ảnh
# grader = MultipleChoiceGrading(pdf_file_path="test1.pdf", answer_key_path="answer_key.txt")

# # Chuyển PDF sang ảnh
# image_path = grader.load_pdf()

# # Tiền xử lý và visualize ảnh
# processed_image, original_image = grader.preprocess_image(image_path)
# grader.visualize_image(processed_image[225:675,1407:1500])

# # Đọc đáp án từ file TXT
# correct_answers = grader.load_answer_key()
# print(correct_answers)

# # Trích xuất số báo danh
# sbd = grader.get_sbd(processed_image, threshold=160)
# print("Số báo danh:", sbd)

# mdt = grader.get_mdt(processed_image, threshold=160)
# print("Mã đề thi:", mdt)

# # Sử dụng lớp MultipleChoiceGrading
# grading = MultipleChoiceGrading(pdf_file_path="test1.pdf", answer_key_path="answer_key.txt")
# annotated_image = grading.process_image()

# # Hiển thị ảnh đã được vẽ bounding boxes
# grading.visualize_image(annotated_image, title="Annotated Image")

# grader = MultipleChoiceGrading(pdf_file_path="test1.pdf", answer_key_path="answer_key.txt")
# sbd, mdt, score, annotated_image = grader.pipeline()
# print(f"Số báo danh: {sbd}")
# print(f"Mã đề thi: {mdt}")
# print(f"Điểm số: {score:.1f}")
# annotated_image_rgb = cv2.cvtColor(annotated_image, cv2.COLOR_BGR2RGB)

# # Hiển thị ảnh
# plt.imshow(annotated_image_rgb)
# plt.axis('off')  # Tắt trục
# plt.show()