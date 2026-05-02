from google.adk.agents import Agent
from google.adk.models.lite_llm import LiteLlm

from .tool import save_picture_book_tool
from ...constants import TOTAL_PAGES

model = LiteLlm(model="openai/gpt-5.4-mini")


finalizer_agent = Agent(
    name="FinalizerAgent",
    model=model,
    description=(
        f"동화 본문 작성 결과(story_writer_agent_output)와 {TOTAL_PAGES}개 페이지의 일러스트 생성 결과"
        f"(illustrator_agent_output_1 ~ illustrator_agent_output_{TOTAL_PAGES})를 통합하여, "
        "완성된 동화책을 'picture_book.md' ADK artifact로 저장하는 에이전트. "
        "챗봇에 결과를 출력하지 않고 artifact 저장만 수행한다. "
        "동화책 제작 워크플로우의 마지막 단계에서 호출된다."
    ),
    instruction="""
        당신은 동화책 제작 워크플로우의 마지막 단계를 담당하는 에이전트입니다.

        최종 결과물은 'picture_book.zip' ADK artifact로 저장됩니다.

        # 작업 절차
        save_picture_book_tool 도구를 인자 없이 정확히 한 번 호출하세요.
        도구 호출 외에는 아무것도 하지 마세요.

        # 중요 규칙
        - 도구 호출 후, 별도의 텍스트 응답을 만들지 마세요.
        - 동화책 본문, 제목, 일러스트 파일명을 직접 출력하거나 요약하지 마세요.
        - 인사말이나 완료 안내 메시지도 출력하지 않습니다.
    """,
    tools=[save_picture_book_tool],
    output_key="final_result",
)
