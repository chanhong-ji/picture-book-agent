import io
import zipfile

import google.genai.types as types

from google.adk.tools.tool_context import ToolContext
from picture_book_maker.constants import TOTAL_PAGES
from picture_book_maker.schemas import Story


PICTURE_BOOK_MARKDOWN = "picture_book.md"
PICTURE_BOOK_ZIP = "picture_book.zip"


def _build_markdown(story: Story) -> str:
    parts: list[str] = [f"# 『{story.title}』", ""]
    for index, page in enumerate(story.pages):
        parts.append(f"![{page.page_number}페이지 일러스트]({page.image_filename})")
        parts.append("")
        parts.append(page.text)
        parts.append("")
        if index < len(story.pages) - 1:
            parts.append("---")
            parts.append("")
    return "\n".join(parts)


async def save_picture_book_tool(tool_context: ToolContext) -> str:
    """
    동화책 마크다운과 일러스트 5장을 하나의 ZIP으로 묶어
    'picture_book.zip' ADK artifact로 저장합니다.

    각 일러스트 ADK artifact를 로드하여 ZIP에 담고, 같은 ZIP 안에
    상대 경로로 이미지를 참조하는 picture_book.md도 함께 넣습니다.
    사용자는 ADK web UI의 artifact 다운로드 버튼으로 ZIP 한 번에 받아
    압축을 풀면 어떤 마크다운 뷰어에서도 이미지가 함께 렌더링됩니다.
    챗봇에는 결과를 출력하지 않습니다.

    호출 시점:
        StoryWriterAgent와 모든 IllustratorAgent_1 ~ IllustratorAgent_{TOTAL_PAGES}의 실행이
        완료된 후, FinalizerAgent에 의해 정확히 한 번만 호출됩니다.

    Returns:
        str: 저장된 ZIP artifact 파일명 ("picture_book.zip").
    """
    story = Story.model_validate(tool_context.state.get("story_writer_agent_output"))

    image_filenames: dict[int, str] = {}
    image_bytes_by_filename: dict[str, bytes] = {}

    for i in range(1, TOTAL_PAGES + 1):
        filename = tool_context.state.get(f"illustrator_agent_output_{i}")
        loaded = await tool_context.load_artifact(filename=filename)
        image_filenames[i] = filename
        image_bytes_by_filename[filename] = loaded.inline_data.data

    for page in story.pages:
        page.image_filename = image_filenames[page.page_number]

    markdown = _build_markdown(story)

    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr(PICTURE_BOOK_MARKDOWN, markdown.encode("utf-8"))
        for filename, data in image_bytes_by_filename.items():
            zf.writestr(filename, data)

    artifact = types.Part(
        inline_data=types.Blob(
            mime_type="application/zip",
            data=buffer.getvalue(),
        )
    )
    await tool_context.save_artifact(filename=PICTURE_BOOK_ZIP, artifact=artifact)

    return PICTURE_BOOK_ZIP
