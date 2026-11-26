from ultralytics import YOLO
import cv2

model = YOLO(r"yolov8s.pt")

# 直接用 source=0，让 YOLO 自己管理摄像头
results = model(
    source=0,
    stream=True,
)

for result in results:
    plotted = result.plot()
    cv2.imshow("YOLO Detection", plotted)
    if cv2.waitKey(1) & 0xFF == 27:  # ESC 退出
        break

# 退出后关闭窗口
cv2.destroyAllWindows()