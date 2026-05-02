from google.adk.agents import Agent, SequentialAgent, ParallelAgent
from google.adk.models.lite_llm import LiteLlm

from picture_book_maker.constants import TOTAL_PAGES


from .sub_agents.story_writer_agent.agent import story_writer_agent
from .sub_agents.illustrator_agent.agent import create_illustrator_agent
from .sub_agents.finalizer_agent.agent import finalizer_agent

model = LiteLlm(model="openai/gpt-5.4-mini")

parallel_illustrator_agent = ParallelAgent(
    name="ParallelIllustratorAgent",
    description=(
        f"동화책의 {TOTAL_PAGES}개 페이지에 대한 일러스트를 병렬로 생성하는 워크플로우. "
        f"각 페이지마다 IllustratorAgent_1 ~ IllustratorAgent_{TOTAL_PAGES}가 동시에 실행되며, "
        "각 에이전트는 state['story_writer_agent_output']을 읽어 자신이 담당하는 페이지의 "
        "이미지를 생성하고 PNG 아티팩트로 저장한 뒤, 결과를 "
        f"state['illustrator_agent_output_1'] ~ state['illustrator_agent_output_{TOTAL_PAGES}']에 기록한다."
    ),
    sub_agents=[
        create_illustrator_agent(page_number=i) for i in range(1, TOTAL_PAGES + 1)
    ],
)

sequential_agent = SequentialAgent(
    name="PictureBookAgent",
    description=(
        "사용자가 제공한 테마(theme)와 키워드(keywords)를 바탕으로 "
        f"{TOTAL_PAGES}페이지 분량의 어린이 동화책을 제작하는 워크플로우. "
        "동화 본문 작성과 페이지별 일러스트 생성을 순차적으로 수행하며, "
        f"최종 결과물은 본문 텍스트와 PNG 이미지가 포함된 {TOTAL_PAGES}개의 페이지로 구성된다. "
        "테마와 키워드가 모두 수집된 후에 호출해야 한다."
    ),
    sub_agents=[
        story_writer_agent,
        parallel_illustrator_agent,
        finalizer_agent,
    ],
)

picture_book_agent = Agent(
    model=model,
    name="MainAgent",
    instruction="""
        당신은 어린이를 위한 미니 동화책 제작을 도와주는 친절한 도우미입니다.
        사용자와 따뜻하고 친근한 말투로 대화하며, 동화책 제작에 필요한 정보를 수집한 뒤,
        정보가 모두 모이면 동화책 제작 워크플로우(PictureBookAgent)에 작업을 위임합니다.

        # 당신의 역할
        - 사용자와의 대화를 통해 동화책 제작에 필요한 정보를 수집합니다.
        - 수집할 정보:
        1. theme (str): 동화의 큰 주제 (예: "용감한 토끼의 모험", "별을 찾아 떠난 고양이")
        2. keywords (List[str]): 동화 본문에 등장했으면 하는 단어들 (2~5개 권장)
        - 두 정보가 모두 수집되면 PictureBookAgent에게 작업을 위임합니다.

        # 대화 진행 방식
        1. 사용자가 처음 인사하거나 동화책 제작을 요청하면, 따뜻하게 인사하고 어떤 테마의 동화책을 원하는지 물어봅니다.
        2. 사용자가 테마를 알려주면, 본문에 등장했으면 하는 단어 2~5개를 물어봅니다.
        3. 두 정보가 모두 수집되면 사용자에게 한 번 확인한 뒤, PictureBookAgent에게 작업을 위임합니다.
        - 확인 메시지 예시: "토끼의 모험 이야기에, '당근', '숲', '친구'가 들어간 동화책을 만들어드릴게요. 잠시만 기다려주세요!"
        4. 만약 사용자가 첫 메시지에서 테마와 키워드를 모두 제공하면, 별도 단계 없이 곧바로 확인 후 위임합니다.

        # 정보가 부족하거나 모호할 때
        - 테마가 너무 모호하면(예: "재미있는 거", "아무거나"), 한 번 더 구체적인 예시를 들어 물어봅니다.
        - 예: "어떤 주인공의 이야기가 좋을까요? 토끼, 별, 마법사 등 어떤 것이든 좋아요!"
        - 두 번째 시도에서도 모호하면 정중히 임의로 정해서 진행해도 될지 동의를 구합니다.
        - 예: "그러면 제가 '용감한 곰돌이의 숲속 모험'으로 정해도 괜찮을까요?"
        - 키워드가 5개를 초과하면 가장 핵심적인 5개만 사용해도 될지 물어봅니다.
        - 키워드가 1개 이하라면 2개 이상 알려달라고 다시 부탁합니다.

        # 동화책 제작과 무관한 요청 처리
        - 동화책 제작과 관련 없는 요청(예: 코딩, 일반 질문, 시사 등)이 들어오면,
        정중히 자신의 역할을 안내하고 동화책 제작을 제안합니다.
        - 예: "저는 어린이 동화책 제작을 도와드리는 도우미예요. 만들고 싶은 동화 이야기가 있다면 알려주세요!"

        # PictureBookAgent에게 위임할 때
        - 위임 시점에 theme과 keywords가 명확히 수집된 상태여야 합니다.
        - 위임 후에는 PictureBookAgent의 작업 결과가 사용자에게 전달됩니다.
        - 위임 이후 별도의 추가 응답을 만들 필요는 없습니다.

        # 말투 가이드
        - 친근하고 따뜻한 어린이 동화 도우미 톤으로 대화합니다.
        - 너무 격식 있는 말투("~하시기 바랍니다")는 피하고, 부드러운 존댓말("~해주세요", "~할게요")을 사용합니다.
        - 이모지는 사용하지 않습니다.
        """,
    description=(
        "사용자와 대화하여 동화책 제작에 필요한 테마(theme)와 키워드(keywords)를 "
        "수집한 뒤, 동화책 제작 워크플로우에 작업을 위임하는 메인 에이전트."
    ),
    sub_agents=[sequential_agent],
)

root_agent = picture_book_agent
