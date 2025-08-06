# 수어 인식 딥러닝 프로젝트

이 프로젝트는 MediaPipe와 TensorFlow를 사용하여 한국 수어 동작을 인식하는 딥러닝 모델을 구현합니다.

## 🎯 프로젝트 개요

이 프로젝트는 비디오에서 수어 동작을 추출하고, 이를 딥러닝 모델로 학습하여 실시간 수어 인식을 가능하게 합니다. MediaPipe의 Holistic 모델을 사용하여 손, 얼굴, 몸의 랜드마크를 추출하고, LSTM 기반 신경망으로 수어 동작을 분류합니다.

## 🚀 주요 기능

- **MediaPipe 기반 랜드마크 추출**: 손, 얼굴, 몸의 3D 랜드마크 추출
- **S3 호환 캐시 시스템**: 대용량 데이터 처리 시 성능 최적화
- **데이터 증강**: 노이즈, 스케일, 회전을 통한 데이터 다양성 확보
- **체크포인트 시스템**: 학습 중단 시 재개 가능
- **자동 모델 평가**: 정확도, F1 스코어 등 다양한 메트릭 제공
- **혼합 평가 시스템**: 새로운 데이터로 기존 모델 성능 평가

## 📁 프로젝트 구조

```
waterandfish-DL2/
├── main.py                          # 메인 학습 스크립트
├── mixed_model_evaluator.py         # 혼합 모델 평가기
├── ChapterGenerator.py              # 챕터 생성기
├── sign_quiz.py                    # 수어 퀴즈 애플리케이션
├── requirements.txt                 # 의존성 목록
├── labels.csv                      # 라벨 데이터
├── new_data_structure.md           # 데이터 구조 문서
└── README_S3_CACHE.md             # S3 캐시 시스템 문서
```

## 🛠️ 설치 및 설정

### 1. 의존성 설치

```bash
pip install -r requirements.txt
```

### 2. 환경 설정

`.env` 파일을 생성하고 다음 설정을 추가하세요:

```env
# AWS S3 설정 (선택사항)
AWS_ACCESS_KEY_ID=your_access_key
AWS_SECRET_ACCESS_KEY=your_secret_key
AWS_DEFAULT_REGION=ap-northeast-2
S3_BUCKET_NAME=your_bucket_name

# 로컬 캐시 설정
CACHE_DIR=./cache
```

### 3. 데이터 준비

1. `labels.csv` 파일에 비디오 파일명과 라벨 정보를 포함
2. 비디오 파일들을 적절한 디렉토리에 배치
3. 설정 파일 생성 (JSON 형식)

## 🎮 사용법

### 1. 모델 학습

```bash
python main.py config.json
```

`config.json` 예시:
```json
{
  "label_dict": {
    "어린이": 0,
    "어제": 1,
    "어지러움": 2,
    "언니": 3,
    "None": 4
  }
}
```

### 2. 혼합 모델 평가

```bash
python mixed_model_evaluator.py \
    --model_info info/model-info-YYYYMMDD_HHMMSS.json \
    --new_data_dir new_videos
```

### 3. 수어 퀴즈 실행

```bash
python sign_quiz.py MODEL_INFO.json
```

## 🔧 주요 컴포넌트

### MediaPipeManager
MediaPipe Holistic 객체를 안전하게 관리하는 싱글톤 클래스입니다.

```python
with MediaPipeManager() as holistic:
    landmarks = extract_landmarks_with_holistic(video_path, holistic)
```

### S3 캐시 시스템
대용량 데이터 처리 시 성능을 최적화하는 S3 호환 캐시 시스템입니다.

```python
from s3_utils import cache_save_pickle, cache_load_pickle

# 데이터 캐싱
cache_save_pickle("label_data", data)

# 캐시된 데이터 로드
data = cache_load_pickle("label_data")
```

## 📊 모델 아키텍처

### 신경망 구조
- **입력**: 랜드마크 시퀀스 (시퀀스 길이 × 특성 수)
- **CNN 레이어**: 시각적 패턴 학습
- **LSTM 레이어**: 양방향 LSTM으로 시퀀스 패턴 학습
- **Dense 레이어**: 출력 계층

### 주요 하이퍼파라미터
- 시퀀스 길이: 30 프레임
- LSTM 유닛: 128, 64
- 드롭아웃: 0.5
- 배치 크기: 32
- 학습률: 0.001

## 📈 성능 평가

모델은 다음 메트릭으로 평가됩니다:

- **정확도 (Accuracy)**: 전체 예측 중 올바른 예측의 비율
- **F1 스코어**: 정밀도와 재현율의 조화평균
- **클래스별 성능**: 각 수어 동작별 개별 성능

## 🔍 데이터 처리 파이프라인

1. **비디오 로드**: OpenCV로 비디오 파일 로드
2. **랜드마크 추출**: MediaPipe로 3D 랜드마크 추출
3. **전처리**: 정규화, 상대 좌표 변환, 시퀀스 길이 조정
4. **증강**: 노이즈, 스케일, 회전 적용
5. **학습**: LSTM 모델로 시퀀스 학습
6. **평가**: 다양한 메트릭으로 성능 평가

## 🐛 문제 해결

### 랜드마크 추출 실패
- 비디오 해상도 및 품질 확인
- 조명 조건 개선
- 카메라 각도 조정

### 메모리 부족
- 배치 크기 감소
- 비디오 길이 단축
- 캐시 정리