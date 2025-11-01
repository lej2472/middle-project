import argparse
import os
import sys
import time

import cv2
import numpy as np
# TFLite Interpreter 사용을 위해 tflite_runtime 모듈을 가져옵니다.
try:
    import tflite_runtime.interpreter as tflite
except ImportError:
    # tflite_runtime 설치가 안 되어 있다면 tensorflow에서 가져옵니다 (비효율적일 수 있음)
    import tensorflow as tf
    tflite = tf.lite
    print("Warning: Using full TensorFlow instead of tflite_runtime. Install tflite-runtime for better performance on Pi.")


import socket, json
import subprocess

# --- 기존 파일에서 유지되는 소켓 통신 설정 (변경 없음) ---
HOST = '127.0.0.1'
PORT = 3105

upload_client = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
try:
    upload_client.connect((HOST, PORT))
except ConnectionRefusedError:
    print(f"Warning: Could not connect to {HOST}:{PORT}. Skipping network data sending.")

def send_cin(con,msg) :
    cin = {'ctname': con, 'con': msg}
    msg = (json.dumps(cin) + '<EOF>')
    upload_client.sendall(msg.encode('utf-8'))

if sys.platform == 'linux':
    from gpiozero import CPUTemperature
# -----------------------------------------------------------------

# input arg parsing (유지)
parser = argparse.ArgumentParser()
parser.add_argument('-f', '--fullscreen', help='Display window in full screen', action='store_true')
parser.add_argument('-d', '--debug', help='Display debug info', action='store_true')
parser.add_argument('-fl', '--flip', help='Flip incoming video signal', action='store_true')
args = parser.parse_args()

# --- TFLite 모델 로드 및 설정 (핵심 수정 부분) ---
TFLITE_MODEL_PATH = 'movenet_lightning1.tflite'
# MoveNet Lightning 모델은 192x192 입력을 사용합니다.
INPUT_SIZE = 192

KEYPOINTS = [
    "nose", "left eye", "right eye", "left ear", "right ear", 
    "left shoulder", "right shoulder", "left elbow", "right elbow", 
    "left wrist", "right wrist", "left hip", "right hip", 
    "left knee", "right knee", "left ankle", "right ankle"
]
EDGES = {
    (0, 1): 'm', (0, 2): 'c', (1, 3): 'm', (2, 4): 'c', (0, 5): 'm', (0, 6): 'c',
    (5, 7): 'm', (7, 9): 'm', (6, 8): 'c', (8, 10): 'c', (5, 6): 'y', (5, 11): 'm',
    (6, 12): 'c', (11, 12): 'y', (11, 13): 'm', (13, 15): 'm', (12, 14): 'c',
    (14, 16): 'c'
}

# 뼈대 그리기 함수 정의
def draw_connections(frame, keypoints, edges, confidence_threshold):
    height, width, _ = frame.shape
    for edge, color in edges.items():
        p1 = edge[0]
        p2 = edge[1]
        
        # 키포인트 좌표와 신뢰도 추출
        # keypoints 배열은 (y, x, score) 순서입니다.
        y1, x1, score1 = keypoints[p1]
        y2, x2, score2 = keypoints[p2]
        
        # 두 키포인트 모두 신뢰도 임계값 이상일 때만 선을 그림
        if score1 > confidence_threshold and score2 > confidence_threshold:
            # 좌표 스케일링
            center_x1 = int(x1 * width)
            center_y1 = int(y1 * height)
            center_x2 = int(x2 * width)
            center_y2 = int(y2 * height)
            
            # 선 그리기 (색상은 고정된 흰색, 두께는 2로 설정)
            # OpenCV 색상 순서는 BGR입니다. (255, 255, 255)는 흰색
            cv2.line(frame, (center_x1, center_y1), (center_x2, center_y2), (255, 255, 255), 2)

try:
    # 1. TFLite 인터프리터 로드
    interpreter = tflite.Interpreter(model_path=TFLITE_MODEL_PATH, num_threads=2)
    interpreter.allocate_tensors()
    
    # 2. 입/출력 텐서 세부 정보 가져오기
    input_details = interpreter.get_input_details()
    output_details = interpreter.get_output_details()
    
    # 입력 텐서의 데이터 타입 확인 (대부분 float32)
    input_dtype = input_details[0]['dtype']
    
    
except Exception as e:
    print(f"Error loading TFLite model: {e}")
    print(f"Make sure '{TFLITE_MODEL_PATH}' file exists and dependencies are installed.")
    sys.exit(1)

# prevents openCL usage and unnecessary logging messages (유지)
cv2.ocl.setUseOpenCL(False)

# get_gpu_temp 함수 (유지)
def get_gpu_temp():
    # 라즈베리파이에서 GPU 온도 측정 (리눅스에서만 작동)
    if sys.platform == 'linux':
        try:
            temp = subprocess.check_output(['vcgencmd measure_temp | egrep -o \'[0-9]*\.[0-9]*\''],
                                            shell=True, universal_newlines=True)
            return str(float(temp))
        except:
            return "N/A"
    return "N/A"

# start the webcam feed
cap = cv2.VideoCapture(0)

# 메인 루프 시작
while True:
    start_time = time.time() # time for fps

    ret, frame = cap.read()
    if not ret:
        break

    # 화면 좌우 반전 (선택 사항)
    if args.flip:
        frame = cv2.flip(frame, 1)

    height, width, _ = frame.shape
    
    # --- 자세 추정 TFLite 로직 (수정된 부분) ---
    
    # 1. 모델 입력에 맞게 이미지 전처리
    # 프레임을 MoveNet 입력 크기(192x192)로 리사이즈
    input_image = cv2.resize(frame, (INPUT_SIZE, INPUT_SIZE))
    # 차원 확장: (192, 192, 3) -> (1, 192, 192, 3)
    input_data = np.expand_dims(input_image, axis=0)
    
    # 데이터 타입 변환 및 정규화
    if input_dtype == np.float32:
        input_data = input_data.astype(np.float32) / 255.0 
    # MoveNet 모델이 uint8 양자화된 경우, 여기에서 양자화 처리가 필요합니다.
    # 일반적인 float32 모델이라고 가정하고 진행합니다.

    # 2. TFLite 추론 실행
    # 입력 텐서에 데이터 설정
    interpreter.set_tensor(input_details[0]['index'], input_data)
    # 추론 실행
    interpreter.invoke()
    # 결과 텐서에서 결과 가져오기
    keypoints_with_scores = interpreter.get_tensor(output_details[0]['index'])
    
    # 예측 결과 형태: (1, 1, 17, 3) 이므로, 키포인트 배열만 추출
    keypoints = keypoints_with_scores[0][0] 
    
    # 3. 예측된 키포인트 그리기
    # 키포인트 배열: y, x, score
    for i, kp in enumerate(keypoints):
        y, x, score = kp
        
        # 신뢰도 임계값 설정 (예: 30% 이상일 때만 그림)
        if score > 0.01: 
            # 좌표를 원본 프레임 크기로 스케일링
            center_x = int(x * width)
            center_y = int(y * height)
            
            # 키포인트를 초록색 원으로 그리기
            cv2.circle(frame, (center_x, center_y), 5, (0, 255, 0), -1)
            
    draw_connections(frame, keypoints, EDGES, confidence_threshold=0.01)
    
    # 4. 소켓으로 자세 정보 전송 (코 키포인트의 좌표와 신뢰도 전송 예시)
    nose_keypoint = keypoints[0] # 코 (첫 번째 키포인트)
    pose_info = {
        "keypoint_name": KEYPOINTS[0],
        "x": int(nose_keypoint[1] * width),
        "y": int(nose_keypoint[0] * height),
        "score": float(nose_keypoint[2])
    }
    # JSON 문자열로 변환하여 소켓 통신
    send_cin("pose", json.dumps(pose_info))
    
    # --- 프레임 표시 및 종료 (유지) ---
    cv2.imshow("Pose Estimation Frame (TFLite)", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()