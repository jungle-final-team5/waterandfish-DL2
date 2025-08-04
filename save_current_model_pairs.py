"""
아래와 같이 주어진 텍스트 배열이 있을 때 아래 클라이언트에 접속해서,  lessons 테이블의 요소들을 검색한 다음 텍스트가 sign_text 필드에 있는 요소들을 찾아서 
그것과 model-data-url 필드에 있는 요소들을 찾아서 매핑한 json 파일을 만들어주세요.

client = MongoClient(mongodb_url, serverSelectionTimeoutMS=5000)

맹견: model-info-20250714_095104.json

선반: model-info-20250714_164931.json

학생: model-info-20250715_105145.json

학교: model-info-20250715_105145.json

해(연): model-info-20250715_105145.json

발: model-info-20250714_111517.json

밑에: model-info-20250714_111517.json

부엌: model-info-20250714_135523.json

볼: model-info-20250714_135523.json (임계값 60%)

어린이: model-info-20250714_203020.json

얼굴: model-info-20250714_205818.json

여자친구: model-info-20250714_205818.json

엘리베이터: model-info-20250714_205818.json

왼쪽: model-info-20250714_233324.json

옥상:model-info-20250714_233324.json

뜨거운물: model-info-20250714_091242.json

독버섯: model-info-20250714_070424.json (임계값 60%)

독극물: model-info-20250714_070424.json

도로: model-info-20250704_042250.json

누나: model-info-20250714_054814.json

놀이터: model-info-20250714_051145.json

논: model-info-20250714_051145.json

남편: model-info-20250714_033307.json

구급차: model-info-20250714_021646.json

구급대원: model-info-20250714_021646.json

계곡: model-info-20250712_192433.json

개: model-info-20250713_225106.json

강풍: model-info-20250713_220223.json

가스: model-info-20250713_202750.json (애니 잘 안 보임)

아빠: model-info-20250712_160011.json (임계값 60%)
"""

import json
from pymongo import MongoClient
from typing import Dict, List, Optional
import os
from dotenv import load_dotenv

load_dotenv()

# MongoDB 연결 설정
mongodb_url = os.getenv("MONGODB_URL")  # 실제 MongoDB URL로 변경하세요

# 검색할 텍스트 배열
search_texts = [
"맹견",

"선반",

"학생",

"학교",

"해(연)",

"발",

"밑에",

"부엌",

"볼",

"어린이",

"얼굴",

"여자친구",

"엘리베이터",

"왼쪽",

"옥상",

"뜨거운물",

"독버섯",

"독극물",

"도로",

"누나",

"놀이터",

"논",

"남편",

"구급차",

"구급대원",

"계곡",

"개",

"강풍",

"가스",

"아빠",
]

def connect_to_mongodb() -> MongoClient:
    """MongoDB에 연결합니다."""
    try:
        client = MongoClient(mongodb_url, serverSelectionTimeoutMS=5000)
        # 연결 테스트
        client.admin.command('ping')
        
        print("MongoDB 연결 성공")
        return client
    except Exception as e:
        print(f"MongoDB 연결 실패: {e}")
        return None

def inspect_database_structure(client: MongoClient):
    """데이터베이스 구조를 조사합니다."""
    db_name = 'waterandfish'
    print("db_name", db_name)
    db = client[db_name]
    
    # 컬렉션 목록 조회
    collections = db.list_collection_names()
    print(f"컬렉션 목록: {collections}")
    
    # Lessons 컬렉션의 문서 수 확인
    lessons_collection = db.Lessons
    
    # 샘플 문서 조회
    sample_docs = list(lessons_collection.find().limit(3))
    print("샘플 문서들:")
    for i, doc in enumerate(sample_docs):
        print(f"문서 {i+1}:")
        for key, value in doc.items():
            print(f"  {key}: {value}")
        print()
    
    # sign_text 필드가 있는 문서들 조회
    sign_text_docs = list(lessons_collection.find({"sign_text": {"$exists": True}}).limit(5))
    print(f"sign_text 필드가 있는 문서들 (최대 5개):")
    for i, doc in enumerate(sign_text_docs):
        print(f"문서 {i+1}: sign_text = '{doc.get('sign_text')}', model_data_url = '{doc.get('model_data_url')}'")
    
    # 검색할 텍스트 중 일부가 실제로 존재하는지 확인
    print("\n검색할 텍스트들의 존재 여부 확인:")
    for text in search_texts[:5]:  # 처음 5개만 확인
        count = lessons_collection.count_documents({"sign_text": text})
        print(f"'{text}': {count}개 문서")

def search_lessons_by_sign_text(client: MongoClient, search_texts: List[str]) -> Dict[str, Optional[str]]:
    """lessons 테이블에서 sign_text 필드로 검색하여 model-data-url과 매핑합니다."""
    db_name = 'waterandfish'
    print("db_name", db_name)
    db = client[db_name]
    lessons_collection = db.Lessons
    
    mapping_result = {}
    
    for text in search_texts:
        try:
            # sign_text 필드에서 정확히 일치하는 문서 검색
            lesson = lessons_collection.find_one({"sign_text": text})
            
            if lesson:
                mapping_result[text] = lesson["model_data_url"]
                print(f"찾음: {text} -> {lesson['model_data_url']}")
            else:
                mapping_result[text] = None
                print(f"찾지 못함: {text}")
                
        except Exception as e:
            print(f"검색 중 오류 발생 ({text}): {e}")
            mapping_result[text] = None
    
    return mapping_result

def save_mapping_to_json(mapping: Dict[str, Optional[str]], filename: str = "model_pairs_mapping.json"):
    """매핑 결과를 JSON 파일로 저장합니다."""
    try:
        with open(filename, 'w', encoding='utf-8') as f:
            json.dump(mapping, f, ensure_ascii=False, indent=2)
        print(f"매핑 결과가 {filename}에 저장되었습니다.")
    except Exception as e:
        print(f"파일 저장 중 오류 발생: {e}")

def main():
    """메인 함수"""
    print("MongoDB 연결 중...")
    client = connect_to_mongodb()
    
    if not client:
        print("MongoDB 연결에 실패했습니다. 스크립트를 종료합니다.")
        return
    
    try:
        print("데이터베이스 구조 조사 중...")
        inspect_database_structure(client)
        
        print("\nlessons 테이블에서 데이터 검색 중...")
        mapping = search_lessons_by_sign_text(client, search_texts)
        
        print("매핑 결과:")
        for text, url in mapping.items():
            status = "✓" if url else "✗"
            print(f"{status} {text}: {url}")
        
        print("\nJSON 파일로 저장 중...")
        save_mapping_to_json(mapping)
        
    except Exception as e:
        print(f"처리 중 오류 발생: {e}")
    
    finally:
        client.close()
        print("MongoDB 연결을 종료했습니다.")

if __name__ == "__main__":
    main()
