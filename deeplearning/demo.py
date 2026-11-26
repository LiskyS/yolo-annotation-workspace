import cv2
import numpy as np

# 1. 读取图像（替换成你自己的象棋图片路径）
img = cv2.imread('qipan.png')
cv2.imshow('original', img)

# 2. 转灰度 + 边缘检测
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
edges = cv2.Canny(gray, 50, 150, apertureSize=3)

# 3. 概率霍夫直线检测
lines = cv2.HoughLinesP(
    edges,
    rho=1,
    theta=np.pi/180,
    threshold=1,
    minLineLength=100,
    maxLineGap=10
)

# 4. 绘制直线（红色线条）
img_lines = img.copy()
for line in lines:
    x1, y1, x2, y2 = line[0]
    cv2.line(img_lines, (x1, y1), (x2, y2), (0, 0, 255), 2)

cv2.imshow('HoughLines', img_lines)

cv2.waitKey(0)
cv2.destroyAllWindows()