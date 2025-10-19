import cv2
from ultralytics import solutions

# Khởi tạo video và định nghĩa vùng đếm
# Chúng ta sẽ mở file video cần xử lý và định nghĩa các điểm để tạo thành vùng đếm đối tượng.

cap = cv2.VideoCapture("samples/highway.mp4")
assert cap.isOpened(), "Error reading video file"
w, h, fps = (
    int(cap.get(x))
    for x in (cv2.CAP_PROP_FRAME_WIDTH, cv2.CAP_PROP_FRAME_HEIGHT, cv2.
    CAP_PROP_FPS)
)
# Define region points
# region_points = [(20, 400), (1080, 400)] # For line counting
region_points = [
    (430, 700),
    (1600, 700),
    (1600, 1080),
    (430, 1080),
] # For rectangle region counting: top left, top right, bottom right, bottom left
# Thiết lập VideoWriter để lưu video kết quả
# Chúng ta cần thiết lập đối tượng VideoWriter để lưu video đã được xử lý với các đối tượng được đếm.

# Video writer
video_writer = cv2.VideoWriter(
    "./run/highway_counted.mp4", cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h)
)
# Khởi tạo ObjectCounter
# Chúng ta sẽ sử dụng ObjectCounter từ thư viện ultralytics.solutions để đếm các đối tượng trong vùng đã định nghĩa.

# Init ObjectCounter
counter = solutions.ObjectCounter(
    show=False, # Display the output
    region=region_points, # Pass region points
    model="yolo11x.pt", # model="yolo11n-obb.pt" for object counting using YOLO11 OBB model.
)
# Xử lý video và đếm đối tượng
# Chúng ta sẽ đọc từng frame của video, áp dụng ObjectCounter để đếm các đối tượng và ghi lại kết quả vào video đầu ra.

# Process video
 while cap.isOpened():
 success, im0 = cap.read()
 if not success:
 print(
 "Video frame is empty or video processing has been successfully
completed."
 )
 break
 im0 = counter.count(im0)
 video_writer.write(im0)
 cap.release()
 video_writer.release()
 cv2.destroyAllWindows()