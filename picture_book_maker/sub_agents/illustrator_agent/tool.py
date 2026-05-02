from openai import AsyncOpenAI

from google.adk.tools.tool_context import ToolContext
import google.genai.types as types
import base64

from picture_book_maker.schemas import Page, Story


client = AsyncOpenAI()


def create_prompt(visual_description: str, text: str) -> str:
    style_guide = (
        "Style: soft watercolor illustration, warm pastel tones, "
        "rounded character shapes, gentle lighting, children's picture book style."
    )
    return (
        f"{style_guide}\n\n" f"Story context: {text}\n\n" f"Scene: {visual_description}"
    )


async def generate_illustration_tool(
    tool_context: ToolContext, page_number: int
) -> str:
    """
    동화책의 특정 페이지에 대한 일러스트 이미지를 생성하고 아티팩트로 저장합니다.

    이 도구는 Story Writer 에이전트가 작성한 동화 데이터를 기반으로,
    각 페이지의 시각 설명(visual_description)을 사용하여 이미지를 생성합니다.
    생성된 이미지는 PNG 파일로 아티팩트(artifact)에 저장되며,
    파일명은 "illustration_{page_number}.png" 형식으로 저장됩니다.


    Args:
        tool_context: ToolContext: 도구 컨텍스트
        page_number: int: 생성할 페이지 번호

    Returns:
        str: 생성된 이미지의 파일명
    """
    story = Story.model_validate(tool_context.state.get("story_writer_agent_output"))
    # page = story.pages[page_number - 1]
    pages = story.pages
    for page_data in pages:
        if page_data.page_number == page_number:
            page = Page.model_validate(page_data)
            break
    else:
        raise ValueError(f"Page number {page_number} not found")

    visual_description = page.visual_description
    text = page.text

    filename = f"illustration_{page_number}.png"

    existing_artifact = await tool_context.load_artifact(filename=filename)
    if existing_artifact:
        return filename

    generated_illustration = await client.images.generate(
        model="gpt-image-1",
        prompt=create_prompt(visual_description, text),
        n=1,
        quality="low",
    )

    image_base64 = generated_illustration.data[0].b64_json
    image_bytes = base64.b64decode(image_base64)
    artifact = types.Part(
        inline_data=types.Blob(
            mime_type="image/png",
            data=image_bytes,
        )
    )
    await tool_context.save_artifact(filename=filename, artifact=artifact)
    tool_context.state[f"illustrator_agent_output_{page_number}"] = filename
    return filename
