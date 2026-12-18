import sys

import cv2
import dlib

# 1. 初始化 dlib 的人脸检测器 (基于 HOG+SVM)
# 对应 PPT 第13页
detector = dlib.get_frontal_face_detector()

# 2. 初始化关键点预测器
# 注意：确保 dat 文件与当前运行的 Python 脚本在同一目录下，或者填写绝对路径
model_path = "shape_predictor_68_face_landmarks.dat"
predictor = dlib.shape_predictor(model_path)

# 3. 打开摄像头或命令行指定的视频文件
# 不带参数时读取默认摄像头；也可以执行 python task1_landmarks.py chunzhi.mp4
source = sys.argv[1] if len(sys.argv) > 1 else 0
cap = cv2.VideoCapture(source)

# 检查摄像头是否成功打开
if not cap.isOpened():
    print("无法打开摄像头，请检查设备连接。")
    exit()

while True:
    # 4. 按帧读取视频
    # ret 是布尔值（读取成功为True），frame 是当前帧的图像矩阵
    ret, frame = cap.read()
    if not ret:
        print("无法获取画面，正在退出...")
        break

    # 为了提高 dlib 检测速度，通常将图像转换为灰度图
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    # 5. 检测人脸
    # faces 是一个包含检测到的人脸矩形框的列表
    faces = detector(gray)

    # 6. 遍历检测到的每一张人脸
    for face in faces:
        # 提取 68 个关键点坐标
        landmarks = predictor(image=gray, box=face)

        # 绘制 68 个关键点
        for n in range(68):
            x = landmarks.part(n).x
            y = landmarks.part(n).y
            # 在 (x, y) 位置画一个半径为 2 的实心绿色圆点
            cv2.circle(frame, (x, y), 2, (0, 255, 0), -1)

        # 绘制人脸矩形框（蓝色，线宽为 2）
        # face.left(), face.top(), face.right(), face.bottom() 获取框的边界坐标
        cv2.rectangle(frame, (face.left(), face.top()), (face.right(), face.bottom()), (255, 0, 0), 2)

    # 7. 显示画面
    cv2.imshow("Face Detection & Landmarks (Press 'q' to quit)", frame)

    # 8. 等待键盘输入，延时 1ms 切换下一帧
    # 如果按下 'q' 键，则退出循环
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# 9. 释放资源并关闭窗口
cap.release()
cv2.destroyAllWindows()
