from pydantic import BaseModel, Field
from typing import List


class Page(BaseModel):
    page_number: int = Field(description="페이지 번호 (1~5)")
    text: str = Field(description="해당 페이지의 동화 본문")
    visual_description: str = Field(
        description="이미지 생성용 프롬프트. 장면, 캐릭터, 배경을 상세히 묘사"
    )
    image_filename: str = Field(description="이미지 파일명")


class Story(BaseModel):
    title: str = Field(description="동화책 제목")
    theme: str = Field(description="입력받은 테마")
    keywords: List[str] = Field(
        description="입력받은 키워드 리스트. 모두 본문에 등장해야 함",
        default_factory=list,
    )
    pages: List[Page] = Field(
        description="정확히 5개의 페이지", min_length=5, max_length=5
    )
