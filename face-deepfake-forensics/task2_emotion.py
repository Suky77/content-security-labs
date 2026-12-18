import sys

import cv2
import dlib
from deepface import DeepFace

# 1. 初始化 dlib 检测器和预测器
detector = dlib.get_frontal_face_detector()
predictor = dlib.shape_predictor("shape_predictor_68_face_landmarks.dat")

# 2. 打开摄像头或命令行指定的视频文件
# 不带参数时读取默认摄像头；也可以执行 python task2_emotion.py chunzhi.mp4
source = sys.argv[1] if len(sys.argv) > 1 else 0
cap = cv2.VideoCapture(source)

if not cap.isOpened():
    print("无法打开摄像头")
    exit()

# 初始化帧计数器
frame_count = 0
# 用于存储 DeepFace 的检测结果，防止没有检测到人脸时报错
current_age = "Unknown"
current_emotion = "Unknown"

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame_count += 1
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = detector(gray)

    for face in faces:
        # --- 绘制任务1的关键点 ---
        landmarks = predictor(image=gray, box=face)
        for n in range(68):
            x = landmarks.part(n).x
            y = landmarks.part(n).y
            cv2.circle(frame, (x, y), 2, (0, 255, 0), -1)
        cv2.rectangle(frame, (face.left(), face.top()), (face.right(), face.bottom()), (255, 0, 0), 2)

        # --- 任务2：每隔10帧进行一次 DeepFace 属性分析 ---
        if frame_count % 10 == 0:
            try:
                # 裁剪出人脸区域，提高 DeepFace 的检测速度
                face_img = frame[face.top():face.bottom(), face.left():face.right()]
                
                # 如果裁剪区域太小，跳过
                if face_img.shape[0] > 20 and face_img.shape[1] > 20:
                    # 调用 DeepFace 分析，这里只需要年龄和表情
                    obj = DeepFace.analyze(img_path=face_img, 
                                           actions=['age', 'emotion'], 
                                           enforce_detection=False, # 因为我们已经裁剪好了，不需要它再检测
                                           silent=True)
                    
                    # DeepFace 返回的是一个列表，取第一个结果
                    current_age = str(obj[0]['age'])
                    current_emotion = obj[0]['dominant_emotion']
                    
            except Exception as e:
                print(f"DeepFace 分析失败: {e}")

        # --- 将属性结果绘制在画面上 ---
        # 在蓝色框上方显示文字
        text_1 = f"Age: {current_age}"
        text_2 = f"Emotion: {current_emotion}"
        
        # cv2.putText(图像, 文字, 坐标, 字体, 缩放大小, 颜色(BGR), 线条粗细)
        cv2.putText(frame, text_1, (face.left(), face.top() - 30), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
        cv2.putText(frame, text_2, (face.left(), face.top() - 5), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)

    cv2.imshow("Task 2: Face Attributes & Emotion", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
