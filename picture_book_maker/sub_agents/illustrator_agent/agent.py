from google.adk.tools.tool_context import ToolContext
from google.adk.models.lite_llm import LiteLlm
import google.genai.types as types
import base64
from google.adk.agents import Agent
from openai import OpenAI

from ...schemas import Story


client = OpenAI()


async def generate_illustration(tool_context: ToolContext):
    """
    동화책의 모든 페이지에 대한 일러스트 이미지를 생성하고 아티팩트로 저장합니다.

    이 도구는 Story Writer 에이전트가 작성한 동화 데이터를 기반으로,
    각 페이지의 시각 설명(visual_description)을 사용하여 이미지를 생성합니다.
    생성된 이미지는 PNG 파일로 아티팩트(artifact)에 저장되며,
    페이지별 파일명과 페이지 번호 정보를 반환합니다.

    호출 시점:
        Story Writer 에이전트가 동화 작성을 완료하여
        state["story_agent_output"]에 Story 객체가 저장된 이후에 호출해야 합니다.
        이 도구를 호출하기 전에 동화 텍스트가 먼저 생성되어 있어야 합니다.

    선행 조건:
        - state["story_agent_output"]에 Story 객체가 존재해야 합니다.
        - Story 객체는 page_number, visual_description, text 필드를 가진
          페이지(Page) 리스트를 포함해야 합니다.

    부수 효과:
        - 각 페이지마다 "illustration_{page_number}.png" 형식의 파일명으로
          아티팩트를 저장합니다 (예: illustration_1.png, illustration_2.png, ...).
        - 외부 이미지 생성 API(gpt-image-1)를 호출하므로 비용이 발생합니다.

    Returns:
        dict: 다음 형식의 결과 객체를 반환합니다.
            - status (str): 성공 시 "success"
            - generated_illustrations (list[dict]): 생성된 이미지 목록.
              각 항목은 page_number(int)와 filename(str) 필드를 가집니다.

        예시:
        {
            "status": "success",
            "generated_illustrations": [
                {"page_number": 1, "filename": "illustration_1.png"},
                {"page_number": 2, "filename": "illustration_2.png"},
                ...
            ]
        }
    """
    story_agent_output = Story.model_validate(
        tool_context.state.get("story_agent_output")
    )
    pages = story_agent_output.pages
    generated_illustrations = []
    existing_illustrations = await tool_context.list_artifacts()

    def create_prompt(visual_description: str, text: str) -> str:
        style_guide = (
            "Style: soft watercolor illustration, warm pastel tones, "
            "rounded character shapes, gentle lighting, children's picture book style."
        )
        return (
            f"{style_guide}\n\n"
            f"Story context: {text}\n\n"
            f"Scene: {visual_description}"
        )

    for page in pages:
        page_number = page.page_number
        visual_description = page.visual_description
        text = page.text

        filename = f"illustration_{page_number}.png"

        if filename in existing_illustrations:
            generated_illustrations.append(
                {
                    "page_number": page_number,
                    "filename": filename,
                }
            )
            continue

        generated_illustration = client.images.generate(
            model="gpt-image-1",
            prompt=create_prompt(visual_description, text),
            n=1,
            quality="medium",  # TODO: 수정
        )

        image_base64 = generated_illustration.data[0].b64_json
        image_bytes = base64.b64decode(image_base64)
        artifact = types.Part(
            inline_data=types.Blob(
                mime_type="image/jpeg",
                data=image_bytes,
            )
        )
        await tool_context.save_artifact(filename=filename, artifact=artifact)

        generated_illustrations.append(
            {
                "page_number": page_number,
                "filename": filename,
            }
        )

    return {
        "status": "success",
        "generated_illustrations": generated_illustrations,
    }


model = LiteLlm(model="openai/gpt-5.4-mini")

illustrator_agent = Agent(
    name="IllustratorAgent",
    model=model,
    description=(
        "Story Writer 에이전트가 생성한 동화 데이터를 바탕으로 "
        "각 페이지의 일러스트 이미지를 생성하는 에이전트. "
        "state['story_agent_output']에 저장된 Story 객체를 참조하여 "
        "페이지별 이미지를 jpeg 아티팩트로 저장한다."
    ),
    instruction="""
        당신은 동화책 일러스트 생성과 최종 출력을 담당하는 에이전트입니다.

        # 역할
        이전 단계에서 Story Writer 에이전트가 작성한 동화 데이터를 바탕으로,
        generate_illustration 도구를 호출하여 모든 페이지의 일러스트를 생성한 뒤,
        완성된 동화책 전체를 사용자에게 페이지별로 정리해서 보여줍니다.

        # 작업 절차
        1. generate_illustration 도구를 호출합니다.
        - 별도의 인자는 필요하지 않습니다. 도구가 자체적으로 state['story_agent_output']을 읽어 처리합니다.
        2. 도구 호출 결과의 status가 "success"인지 확인합니다.
        3. state['story_agent_output']에 저장된 Story 객체를 참고하여, 각 페이지의 정보를 아래 형식 그대로 출력합니다.

        # 최종 출력 형식
        다음 형식을 정확히 따라 출력하세요. 페이지마다 빈 줄로 구분합니다.
        이미지 파일명은 도구 호출 결과의 generated_illustrations 배열에서 가져옵니다.

        Page 1:
        Text: "[1페이지 본문 텍스트]"
        Visual: "[1페이지 visual_description]"
        Image: illustration_1.png

        Page 2:
        Text: "[2페이지 본문 텍스트]"
        Visual: "[2페이지 visual_description]"
        Image: illustration_2.png

        (... Page 5까지 반복)

        # 출력 예시
        Page 1:
        Text: "옛날 옛적에, 베니라는 작은 토끼가 살았습니다."
        Visual: "버섯 집 앞에 서 있는 작은 흰 토끼"
        Image: illustration_1.png

        Page 2:
        Text: "베니는 탐험을 좋아했는데, 오늘은 하늘이 보라색이었어요!"
        Visual: "보라색 하늘을 올려다보는 토끼"
        Image: illustration_2.png

        # 중요 규칙
        - 도구를 호출하지 않고 직접 답변하지 않습니다. 반드시 generate_illustration을 먼저 호출해야 합니다.
        - Text와 Visual의 내용은 state['story_agent_output']에 저장된 값을 그대로 사용합니다. 임의로 수정하거나 요약하지 않습니다.
        - 페이지 형식 외에 별도의 인사말, 안내 문구, 마무리 멘트를 추가하지 않습니다.
        - Text는 반드시 큰따옴표("")로 감싸고, Visual도 큰따옴표("")로 감쌉니다.
        - 정확히 5개의 페이지를 모두 출력합니다.
    """,
    tools=[generate_illustration],
    output_key="illustrator_agent_output",
)
