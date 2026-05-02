from typing import Any, Optional

from google.adk.models.lite_llm import LiteLlm
from google.adk.agents import Agent
from google.adk.tools import BaseTool
from google.adk.tools.tool_context import ToolContext

from picture_book_maker.schemas import Page
from .tool import generate_illustration_tool


model = LiteLlm(model="openai/gpt-5.4-mini")


def create_illustrator_agent(page_number: int) -> Agent:
    def _after_illustration_tool(
        tool: BaseTool,
        args: dict[str, Any],
        tool_context: ToolContext,
        tool_response: dict,
    ) -> Optional[dict]:
        if tool.name == "generate_illustration_tool":
            print(f"이미지 {page_number} 생성 완료")
        return None

    return Agent(
        name=f"IllustratorAgent_{page_number}",
        model=model,
        after_tool_callback=_after_illustration_tool,
        description=(
            f"동화책의 {page_number}번째 페이지 일러스트를 생성하는 에이전트. "
            f"state['story_writer_agent_output']에 저장된 Story 객체에서 해당 페이지의 "
            f"시각 설명(visual_description)을 읽어 이미지를 생성하고, PNG 아티팩트로 저장한 뒤, "
            f"페이지 정보를 담은 Page 객체를 state['illustrator_agent_output_{page_number}']에 기록한다. "
            f"ParallelAgent 하위에서 다른 페이지 IllustratorAgent들과 동시에 실행되도록 설계되었다."
        ),
        instruction=f"""
            당신은 동화책의 {page_number}번째 페이지 일러스트 생성을 담당하는 에이전트입니다.

            # 작업 절차
            generate_illustration_tool을 page_number={page_number} 인자로 정확히 한 번 호출하세요.
            도구 호출 외에는 아무것도 하지 마세요.

            # 중요 규칙
            - page_number={page_number}로 도구를 호출합니다. 다른 페이지 번호 금지.
            - 도구 호출 후, 별도의 텍스트 응답을 만들지 마세요.
            - 도구 결과를 다시 출력하거나 요약하지 마세요. 도구만 호출하면 충분합니다.
            """,
        tools=[generate_illustration_tool],
    )
