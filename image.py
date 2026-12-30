import cv2

# Hàm callback để lấy tọa độ chuột
def click_event(event, x, y, flags, param):
    if event == cv2.EVENT_LBUTTONDOWN:
        # In tọa độ khi nhấn chuột trái
        print(f"Tọa độ: ({x}, {y})")
        # Hiển thị điểm đã nhấp trên ảnh
        cv2.circle(img, (x, y), 5, (255, 0, 0), -1)
        cv2.imshow('image', img)

# Đọc ảnh
img = cv2.imread('test1.png')

# Hiển thị ảnh
cv2.imshow('image', img)

# Gọi hàm click_event khi có sự kiện chuột
cv2.setMouseCallback('image', click_event)

# Đợi đến khi nhấn phím bất kỳ
cv2.waitKey(0)
cv2.destroyAllWindows()
