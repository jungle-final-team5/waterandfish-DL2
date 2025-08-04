#!/usr/bin/env python3
"""
Mixed Model Evaluator
기존 모델에 새로운 데이터를 혼합하여 객관적인 성능 지표를 얻는 스크립트

사용법:
python mixed_model_evaluator.py --model_info path/to/model-info.json --new_data_dir path/to/new/videos
"""

import os
import cv2
import numpy as np
import mediapipe as mp
import json
import argparse
import pickle
from datetime import datetime
from tqdm import tqdm
from sklearn.metrics import f1_score, accuracy_score, classification_report
import tensorflow as tf
from tensorflow.keras.models import load_model
import logging
from pathlib import Path

# 로깅 설정
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# MediaPipe 설정
MEDIAPIPE_STATIC_IMAGE_MODE = False
MEDIAPIPE_MODEL_COMPLEXITY = 2
MEDIAPIPE_SMOOTH_LANDMARKS = True
MEDIAPIPE_ENABLE_SEGMENTATION = False
MEDIAPIPE_SMOOTH_SEGMENTATION = True
MEDIAPIPE_MIN_DETECTION_CONFIDENCE = 0.5
MEDIAPIPE_MIN_TRACKING_CONFIDENCE = 0.5

# 시퀀스 길이 설정
TARGET_SEQ_LENGTH = 60

class MediaPipeManager:
    """MediaPipe 객체를 안전하게 관리하는 컨텍스트 매니저"""
    
    def __init__(self):
        self.holistic = mp.solutions.holistic.Holistic(
            static_image_mode=MEDIAPIPE_STATIC_IMAGE_MODE,
            model_complexity=MEDIAPIPE_MODEL_COMPLEXITY,
            smooth_landmarks=MEDIAPIPE_SMOOTH_LANDMARKS,
            enable_segmentation=MEDIAPIPE_ENABLE_SEGMENTATION,
            smooth_segmentation=MEDIAPIPE_SMOOTH_SEGMENTATION,
            min_detection_confidence=MEDIAPIPE_MIN_DETECTION_CONFIDENCE,
            min_tracking_confidence=MEDIAPIPE_MIN_TRACKING_CONFIDENCE,
        )
    
    def __enter__(self):
        return self.holistic
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        self.holistic.close()

def extract_landmarks_from_video(video_path, holistic):
    """비디오에서 MediaPipe 랜드마크를 추출합니다."""
    try:
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            logger.error(f"비디오를 열 수 없습니다: {video_path}")
            return None
        
        landmarks_list = []
        frame_count = 0
        
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
            
            # BGR을 RGB로 변환
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = holistic.process(rgb_frame)
            
            # 랜드마크 데이터 수집
            frame_landmarks = {
                "pose": results.pose_landmarks,
                "left_hand": results.left_hand_landmarks,
                "right_hand": results.right_hand_landmarks,
                "face": results.face_landmarks,
            }
            landmarks_list.append(frame_landmarks)
            frame_count += 1
            
            # 메모리 효율성을 위해 최대 프레임 수 제한
            if frame_count >= TARGET_SEQ_LENGTH * 2:
                break
        
        cap.release()
        return landmarks_list if landmarks_list else None
        
    except Exception as e:
        logger.error(f"랜드마크 추출 중 오류: {e}")
        return None

def preprocess_landmarks(landmarks_list):
    """랜드마크를 모델 입력 형태로 전처리합니다."""
    if not landmarks_list:
        return np.zeros((TARGET_SEQ_LENGTH, 675))
    
    processed_sequence = []
    
    for frame_landmarks in landmarks_list:
        frame_vector = []
        
        # Pose landmarks (33개, 각각 x, y, z, visibility)
        if frame_landmarks["pose"]:
            for landmark in frame_landmarks["pose"].landmark:
                frame_vector.extend([landmark.x, landmark.y, landmark.z, landmark.visibility])
        else:
            frame_vector.extend([0.0] * 132)  # 33 * 4
        
        # Left hand landmarks (21개, 각각 x, y, z)
        if frame_landmarks["left_hand"]:
            for landmark in frame_landmarks["left_hand"].landmark:
                frame_vector.extend([landmark.x, landmark.y, landmark.z])
        else:
            frame_vector.extend([0.0] * 63)  # 21 * 3
        
        # Right hand landmarks (21개, 각각 x, y, z)
        if frame_landmarks["right_hand"]:
            for landmark in frame_landmarks["right_hand"].landmark:
                frame_vector.extend([landmark.x, landmark.y, landmark.z])
        else:
            frame_vector.extend([0.0] * 63)  # 21 * 3
        
        # Face landmarks (468개, 각각 x, y, z)
        if frame_landmarks["face"]:
            for landmark in frame_landmarks["face"].landmark:
                frame_vector.extend([landmark.x, landmark.y, landmark.z])
        else:
            frame_vector.extend([0.0] * 1404)  # 468 * 3
        
        processed_sequence.append(frame_vector)
    
    # 시퀀스 길이 정규화
    sequence = np.array(processed_sequence, dtype=np.float32)
    
    if len(sequence) > TARGET_SEQ_LENGTH:
        # 시퀀스가 길면 중간 부분을 추출
        start_idx = (len(sequence) - TARGET_SEQ_LENGTH) // 2
        sequence = sequence[start_idx:start_idx + TARGET_SEQ_LENGTH]
    elif len(sequence) < TARGET_SEQ_LENGTH:
        # 시퀀스가 짧으면 마지막 프레임으로 패딩
        padding = np.tile(sequence[-1:], (TARGET_SEQ_LENGTH - len(sequence), 1))
        sequence = np.vstack([sequence, padding])
    
    return sequence

def normalize_sequence_length(sequence, target_length=60):
    """시퀀스 길이를 정규화합니다."""
    if len(sequence) == target_length:
        return sequence
    elif len(sequence) > target_length:
        # 중간 부분 추출
        start_idx = (len(sequence) - target_length) // 2
        return sequence[start_idx:start_idx + target_length]
    else:
        # 마지막 프레임으로 패딩
        padding = np.tile(sequence[-1:], (target_length - len(sequence), 1))
        return np.vstack([sequence, padding])

def extract_dynamic_features(sequence):
    """속도와 가속도 특징을 추출합니다."""
    velocity = np.diff(sequence, axis=0, prepend=sequence[0:1])
    acceleration = np.diff(velocity, axis=0, prepend=velocity[0:1])
    dynamic_features = np.concatenate([sequence, velocity, acceleration], axis=1)
    return dynamic_features

def convert_to_relative_coordinates(landmarks_list):
    """절대 좌표를 어깨 중심 상대 좌표계로 변환합니다."""
    relative_landmarks = []

    for frame in landmarks_list:
        if not frame["pose"]:
            relative_landmarks.append(frame)
            continue

        pose_landmarks = frame["pose"].landmark

        left_shoulder = pose_landmarks[11]
        right_shoulder = pose_landmarks[12]
        shoulder_center_x = (left_shoulder.x + right_shoulder.x) / 2
        shoulder_center_y = (left_shoulder.y + right_shoulder.y) / 2
        shoulder_center_z = (left_shoulder.z + right_shoulder.z) / 2

        shoulder_width = abs(right_shoulder.x - left_shoulder.x)
        if shoulder_width == 0:
            shoulder_width = 1.0

        new_frame = {}

        if frame["pose"]:
            relative_pose = []
            for landmark in pose_landmarks:
                rel_x = (landmark.x - shoulder_center_x) / shoulder_width
                rel_y = (landmark.y - shoulder_center_y) / shoulder_width
                rel_z = (landmark.z - shoulder_center_z) / shoulder_width
                relative_pose.append([rel_x, rel_y, rel_z])
            new_frame["pose"] = relative_pose

        for hand_key in ["left_hand", "right_hand"]:
            if frame[hand_key]:
                relative_hand = []
                for landmark in frame[hand_key].landmark:
                    rel_x = (landmark.x - shoulder_center_x) / shoulder_width
                    rel_y = (landmark.y - shoulder_center_y) / shoulder_width
                    rel_z = (landmark.z - shoulder_center_z) / shoulder_width
                    relative_hand.append([rel_x, rel_y, rel_z])
                new_frame[hand_key] = relative_hand
            else:
                new_frame[hand_key] = None

        relative_landmarks.append(new_frame)

    return relative_landmarks

def improved_preprocess_landmarks(landmarks_list):
    """개선된 랜드마크 전처리 함수."""
    if not landmarks_list:
        return np.zeros((TARGET_SEQ_LENGTH, 675))

    relative_landmarks = convert_to_relative_coordinates(landmarks_list)

    processed_frames = []
    for frame in relative_landmarks:
        combined = []
        for key in ["pose", "left_hand", "right_hand"]:
            if frame[key]:
                if isinstance(frame[key], list):
                    combined.extend(frame[key])
                else:
                    combined.extend([[l.x, l.y, l.z] for l in frame[key].landmark])
            else:
                num_points = {"pose": 33, "left_hand": 21, "right_hand": 21}[key]
                combined.extend([[0, 0, 0]] * num_points)

        if combined:
            processed_frames.append(np.array(combined).flatten())
        else:
            processed_frames.append(np.zeros(75 * 3))

    if not processed_frames:
        return np.zeros((TARGET_SEQ_LENGTH, 675))

    sequence = np.array(processed_frames)

    if len(sequence) > 0:
        try:
            sequence = normalize_sequence_length(sequence, TARGET_SEQ_LENGTH)
            sequence = extract_dynamic_features(sequence)

            # 정규화 개선: 더 강한 정규화
            sequence = (sequence - np.mean(sequence)) / (np.std(sequence) + 1e-8)

            return sequence
        except Exception as e:
            logger.warning(f"시퀀스 처리 중 오류 발생: {e}")
            return np.zeros((TARGET_SEQ_LENGTH, 675))

    return np.zeros((TARGET_SEQ_LENGTH, 675))

def load_model_and_info(model_info_path):
    """모델과 모델 정보를 로드합니다."""
    try:
        # 모델 정보 로드
        with open(model_info_path, 'r', encoding='utf-8') as f:
            model_info = json.load(f)
        
        # 필수 필드 검증
        required_fields = ['model_path', 'labels', 'input_shape', 'label_mapping']
        missing_fields = [field for field in required_fields if field not in model_info]
        if missing_fields:
            logger.error(f"모델 정보에 필수 필드가 누락되었습니다: {missing_fields}")
            return None, None
        
        # 모델 경로 처리
        model_path = model_info['model_path']
        
        # 상대 경로인 경우 절대 경로로 변환
        if not os.path.isabs(model_path):
            # 먼저 info 파일과 같은 디렉토리에서 찾기
            model_path = os.path.join(os.path.dirname(model_info_path), model_path)
            
            # 파일이 존재하지 않으면 models 디렉토리에서 찾기
            if not os.path.exists(model_path):
                models_dir = os.path.join(os.path.dirname(model_info_path), 'models')
                model_path = os.path.join(models_dir, os.path.basename(model_info['model_path']))
                
                # 여전히 존재하지 않으면 현재 작업 디렉토리의 models에서 찾기
                if not os.path.exists(model_path):
                    current_models_dir = os.path.join(os.getcwd(), 'models')
                    model_path = os.path.join(current_models_dir, os.path.basename(model_info['model_path']))
        
        # 모델 파일 존재 확인
        if not os.path.exists(model_path):
            logger.error(f"모델 파일을 찾을 수 없습니다: {model_path}")
            logger.error(f"현재 작업 디렉토리: {os.getcwd()}")
            logger.error(f"모델 정보 파일: {model_info_path}")
            return None, None
        
        logger.info(f"모델 파일 경로: {model_path}")
        
        # 모델 로드
        model = load_model(model_path)
        
        # 모델 입력 형태 검증
        expected_input_shape = tuple(model_info['input_shape'])
        actual_input_shape = model.input_shape[1:]  # 배치 차원 제외
        if expected_input_shape != actual_input_shape:
            logger.warning(f"모델 입력 형태 불일치: 예상 {expected_input_shape}, 실제 {actual_input_shape}")
        
        logger.info(f"모델 로드 완료: {model_path}")
        logger.info(f"라벨: {model_info['labels']}")
        logger.info(f"입력 형태: {model_info['input_shape']}")
        logger.info(f"라벨 매핑: {model_info['label_mapping']}")
        
        return model, model_info
        
    except Exception as e:
        logger.error(f"모델 로드 실패: {e}")
        logger.error(f"모델 정보 파일: {model_info_path}")
        return None, None

def process_new_videos(new_data_dir, holistic, model_info):
    """새로운 비디오들을 처리합니다."""
    logger.info(f"새로운 비디오 처리 시작: {new_data_dir}")
    
    video_data = []
    supported_extensions = ['.mp4', '.avi', '.mov', '.mkv', '.wmv']
    
    # 비디오 파일 찾기
    video_files = []
    for ext in supported_extensions:
        video_files.extend(Path(new_data_dir).rglob(f"*{ext}"))
        video_files.extend(Path(new_data_dir).rglob(f"*{ext.upper()}"))
    
    if not video_files:
        logger.warning(f"지원되는 비디오 파일을 찾을 수 없습니다: {new_data_dir}")
        return []
    
    logger.info(f"발견된 비디오 파일 수: {len(video_files)}")
    
    # 라벨 통계 초기화
    label_counts = {label: 0 for label in model_info['labels']}
    unknown_labels = set()
    
    for video_file in tqdm(video_files, desc="새로운 비디오 처리"):
        try:
            # 파일명에서 라벨 추출 (개선된 방법)
            filename = video_file.stem
            label = None
            
            # 여러 라벨 추출 방법 시도
            if '_' in filename:
                # 방법 1: 첫 번째 언더스코어 이전 부분
                potential_label = filename.split('_')[0]
                if potential_label in model_info['labels']:
                    label = potential_label
                else:
                    # 방법 2: 디렉토리명 사용
                    parent_dir = video_file.parent.name
                    if parent_dir in model_info['labels']:
                        label = parent_dir
                    else:
                        # 방법 3: 파일명에서 라벨 패턴 찾기
                        for known_label in model_info['labels']:
                            if known_label in filename:
                                label = known_label
                                break
            
            # 라벨을 찾지 못한 경우
            if label is None:
                unknown_labels.add(filename)
                logger.warning(f"라벨을 찾을 수 없음: {video_file}")
                continue
            
            # 라벨이 모델의 라벨에 포함되어 있는지 확인
            if label not in model_info['labels']:
                unknown_labels.add(label)
                logger.warning(f"알 수 없는 라벨 '{label}' 건너뛰기: {video_file}")
                continue
            
            # 랜드마크 추출
            landmarks = extract_landmarks_from_video(str(video_file), holistic)
            if not landmarks:
                logger.warning(f"랜드마크 추출 실패: {video_file}")
                continue
            
            # 전처리
            processed_sequence = improved_preprocess_landmarks(landmarks)
            if processed_sequence is None:
                logger.warning(f"전처리 실패: {video_file}")
                continue
                
            if processed_sequence.shape != tuple(model_info['input_shape']):
                logger.warning(f"시퀀스 형태 불일치: {video_file} - 예상 {model_info['input_shape']}, 실제 {processed_sequence.shape}")
                continue
            
            video_data.append({
                'sequence': processed_sequence,
                'label': label,
                'filename': str(video_file)
            })
            
            label_counts[label] += 1
            logger.info(f"✅ 처리 완료: {video_file.name} -> {label}")
            
        except Exception as e:
            logger.error(f"비디오 처리 중 오류: {video_file} - {e}")
            continue
    
    # 처리 결과 통계 출력
    logger.info(f"새로운 비디오 처리 완료: {len(video_data)}개 성공")
    logger.info("라벨별 처리 결과:")
    for label, count in label_counts.items():
        logger.info(f"  {label}: {count}개")
    
    if unknown_labels:
        logger.warning(f"알 수 없는 라벨들: {unknown_labels}")
    
    return video_data

def load_existing_test_data(model_info):
    """기존 테스트 데이터를 로드합니다."""
    logger.info("기존 테스트 데이터 로드 중...")
    
    # 모델 정보에서 테스트 데이터 경로 추정
    # 실제 구현에서는 테스트 데이터가 저장된 경로를 지정해야 함
    test_data_path = os.path.join(os.path.dirname(model_info['model_path']), 'test_data.pkl')
    
    if os.path.exists(test_data_path):
        try:
            with open(test_data_path, 'rb') as f:
                test_data = pickle.load(f)
            logger.info(f"기존 테스트 데이터 로드 완료: {len(test_data)}개")
            return test_data
        except Exception as e:
            logger.error(f"기존 테스트 데이터 로드 실패: {e}")
    
    logger.warning("기존 테스트 데이터를 찾을 수 없습니다. 새로운 데이터만 사용합니다.")
    return []

def evaluate_mixed_data(model, model_info, new_data, existing_test_data=None):
    """혼합 데이터로 모델을 평가합니다."""
    logger.info("혼합 데이터로 모델 평가 시작...")
    
    # 데이터 준비
    all_data = new_data.copy()
    if existing_test_data:
        all_data.extend(existing_test_data)
    
    if not all_data:
        logger.error("평가할 데이터가 없습니다.")
        return None
    
    # 데이터 분리
    try:
        sequences = np.array([item['sequence'] for item in all_data])
        labels = [item['label'] for item in all_data]
        filenames = [item['filename'] for item in all_data]
    except KeyError as e:
        logger.error(f"데이터 구조 오류: {e}")
        return None
    
    # 라벨 매핑 검증
    label_to_index = model_info.get('label_mapping', {})
    if not label_to_index:
        logger.error("라벨 매핑이 없습니다.")
        return None
    
    # 모든 라벨이 매핑에 있는지 확인
    missing_labels = set(labels) - set(label_to_index.keys())
    if missing_labels:
        logger.error(f"라벨 매핑에 없는 라벨들: {missing_labels}")
        return None
    
    try:
        label_indices = [label_to_index[label] for label in labels]
    except KeyError as e:
        logger.error(f"라벨 매핑 오류: {e}")
        return None
    
    # 예측
    try:
        predictions = model.predict(sequences, verbose=0)
        predicted_indices = np.argmax(predictions, axis=1)
    except Exception as e:
        logger.error(f"모델 예측 중 오류: {e}")
        return None
    
    # 인덱스를 라벨로 변환
    index_to_label = {v: k for k, v in label_to_index.items()}
    predicted_labels = [index_to_label[idx] for idx in predicted_indices]
    
    # 예측 결과 분석
    logger.info("예측 결과 분석:")
    prediction_stats = {}
    for label in model_info['labels']:
        actual_count = labels.count(label)
        predicted_count = predicted_labels.count(label)
        prediction_stats[label] = {
            'actual': actual_count,
            'predicted': predicted_count
        }
        logger.info(f"  {label}: 실제 {actual_count}개, 예측 {predicted_count}개")
    
    # 성능 계산
    try:
        accuracy = accuracy_score(labels, predicted_labels)
        f1_macro = f1_score(labels, predicted_labels, average='macro')
        f1_weighted = f1_score(labels, predicted_labels, average='weighted')
    except Exception as e:
        logger.error(f"성능 계산 중 오류: {e}")
        return None
    
    # 클래스별 F1 스코어
    f1_scores_per_class = {}
    for label in model_info['labels']:
        if label in labels:
            try:
                f1_scores_per_class[label] = f1_score(
                    [1 if l == label else 0 for l in labels],
                    [1 if l == label else 0 for l in predicted_labels],
                    average='binary'
                )
            except Exception as e:
                logger.warning(f"{label} 클래스 F1 스코어 계산 실패: {e}")
                f1_scores_per_class[label] = 0.0
        else:
            f1_scores_per_class[label] = 0.0
    
    # 클래스별 정확도
    class_accuracies = {}
    for label in model_info['labels']:
        if label in labels:
            label_indices = [i for i, l in enumerate(labels) if l == label]
            if label_indices:
                correct = sum(1 for i in label_indices if predicted_labels[i] == label)
                class_accuracies[label] = correct / len(label_indices)
            else:
                class_accuracies[label] = 0.0
        else:
            class_accuracies[label] = 0.0
    
    # 결과 출력
    logger.info("=" * 50)
    logger.info("혼합 데이터 평가 결과")
    logger.info("=" * 50)
    logger.info(f"전체 데이터 수: {len(all_data)}")
    logger.info(f"새로운 데이터 수: {len(new_data)}")
    if existing_test_data:
        logger.info(f"기존 테스트 데이터 수: {len(existing_test_data)}")
    
    logger.info(f"전체 정확도: {accuracy:.4f}")
    logger.info(f"F1 스코어 (Macro): {f1_macro:.4f}")
    logger.info(f"F1 스코어 (Weighted): {f1_weighted:.4f}")
    
    logger.info("\n클래스별 F1 스코어:")
    for label, f1 in f1_scores_per_class.items():
        logger.info(f"  {label}: {f1:.4f}")
    
    logger.info("\n클래스별 정확도:")
    for label, acc in class_accuracies.items():
        logger.info(f"  {label}: {acc:.4f}")
    
    # 상세 분류 리포트
    try:
        logger.info("\n상세 분류 리포트:")
        logger.info(classification_report(labels, predicted_labels, target_names=model_info['labels']))
    except Exception as e:
        logger.warning(f"상세 분류 리포트 생성 실패: {e}")
    
    # 결과 저장
    results = {
        'evaluation_time': datetime.now().isoformat(),
        'total_samples': len(all_data),
        'new_data_samples': len(new_data),
        'existing_test_samples': len(existing_test_data) if existing_test_data else 0,
        'accuracy': accuracy,
        'f1_score_macro': f1_macro,
        'f1_score_weighted': f1_weighted,
        'f1_scores_per_class': f1_scores_per_class,
        'class_accuracies': class_accuracies,
        'prediction_stats': prediction_stats,
        'predictions': list(zip(filenames, labels, predicted_labels))
    }
    
    # 결과 파일 저장
    output_dir = "mixed_evaluation_results"
    os.makedirs(output_dir, exist_ok=True)
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    results_file = os.path.join(output_dir, f"mixed_evaluation_{timestamp}.json")
    
    try:
        with open(results_file, 'w', encoding='utf-8') as f:
            json.dump(results, f, ensure_ascii=False, indent=2)
        logger.info(f"\n결과가 저장되었습니다: {results_file}")
    except Exception as e:
        logger.error(f"결과 저장 실패: {e}")
    
    return results

def main():
    parser = argparse.ArgumentParser(description='혼합 데이터로 모델 성능 평가')
    parser.add_argument('--model_info', required=True, help='모델 정보 JSON 파일 경로')
    parser.add_argument('--new_data_dir', required=True, help='새로운 비디오 데이터 디렉토리')
    parser.add_argument('--existing_test_data', help='기존 테스트 데이터 파일 경로 (선택사항)')
    
    args = parser.parse_args()
    
    # 모델과 모델 정보 로드
    model, model_info = load_model_and_info(args.model_info)
    if model is None or model_info is None:
        return
    
    # MediaPipe 초기화
    with MediaPipeManager() as holistic:
        # 새로운 비디오 처리
        new_data = process_new_videos(args.new_data_dir, holistic, model_info)
        
        # 기존 테스트 데이터 로드 (선택사항)
        existing_test_data = None
        if args.existing_test_data and os.path.exists(args.existing_test_data):
            try:
                with open(args.existing_test_data, 'rb') as f:
                    existing_test_data = pickle.load(f)
                logger.info(f"기존 테스트 데이터 로드 완료: {len(existing_test_data)}개")
            except Exception as e:
                logger.error(f"기존 테스트 데이터 로드 실패: {e}")
        
        # 혼합 데이터로 평가
        results = evaluate_mixed_data(model, model_info, new_data, existing_test_data)
        
        if results:
            logger.info("✅ 혼합 데이터 평가 완료!")
        else:
            logger.error("❌ 혼합 데이터 평가 실패!")

if __name__ == "__main__":
    main() 