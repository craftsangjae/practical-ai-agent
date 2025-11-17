# Langgraph Agent 개발하기 (2) Agent의 메트릭들을 어떻게 수집할까?

## 들어가며

Production 수준의 AI Agent를 운영하려면 단순히 동작하는 것만으로는 부족합니다. **첫 토큰 응답 시간(TTFT)**, **전체 처리 시간**, **토큰 사용량** 등의 메트릭을 수집하고 모니터링해야 서비스 품질을 개선할 수 있습니다.

이번 글에서는 Langgraph의 Callback 메커니즘을 활용하여 Agent의 주요 메트릭을 수집하는 방법을 다뤄보겠습니다.

## 왜 메트릭 수집이 중요한가?

AI Agent 서비스를 운영하다 보면 다음과 같은 질문들에 답해야 합니다:

- 사용자는 얼마나 빠르게 첫 응답을 받고 있나?
- 특정 Tool의 실행 시간이 전체 응답 시간에 얼마나 영향을 미치나?
- 어떤 요청이 가장 많은 토큰을 소비하는가?

이러한 질문들에 답하기 위해서는 체계적인 메트릭 수집이 필수입니다. Langgraph는 LangChain의 Callback 시스템을 그대로 활용할 수 있어, 다양한 이벤트를 모니터링할 수 있습니다.

## Langgraph의 Callback 시스템

Langgraph는 LangChain의 `BaseCallbackHandler`를 상속받아 커스텀 Callback을 구현할 수 있습니다. Callback Handler는 다음과 같은 이벤트들을 감지할 수 있습니다:

- `on_llm_start`: LLM 호출 시작
- `on_llm_new_token`: 새로운 토큰 생성 (스트리밍)
- `on_llm_end`: LLM 호출 완료
- `on_tool_start`: Tool 실행 시작
- `on_tool_end`: Tool 실행 완료

이 외에도 다양한 Callback Handler가 존재하는데, [Langchain의 공식문서](https://reference.langchain.com/python/langchain_core/callbacks/#langchain_core.callbacks.base.BaseCallbackHandler)에 자세하게 나타나 있습니다.

![](./misc/callbackhandler-list.png)

이 이벤트들을 활용하면, 다양한 메트릭을 Langchain 내 Message에 쉽게 기록할 수 있습니다.

## 예제 1: TTFT(Time To First Token) 측정하기

첫 토큰 응답 시간은 사용자 경험에 직접적인 영향을 미치는 중요한 메트릭입니다. 사용자는 빠른 첫 응답을 통해 시스템이 작동하고 있다는 피드백을 받을 수 있습니다.

### TTFT Callback Handler 구현

```python
from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.outputs import LLMResult
from uuid import UUID
import time

class TTFTCallbackHandler(BaseCallbackHandler):
    """TTFT(Time To First Token) Callback. AIMessage의 additional_kwargs에 저장"""
    
    def __init__(self):
        self.start_cache = {}
        self.ttft_cache = {}

    def on_llm_start(self, serialized, prompts, run_id: UUID, **kwargs):
        # LLM 호출 시작 시간 기록
        self.start_cache[run_id] = time.perf_counter()

    def on_llm_new_token(self, token: str, run_id: UUID, **kwargs):
        # 첫 토큰이 생성되는 순간의 시간 계산
        if s_time := self.start_cache.pop(run_id, None):
            self.ttft_cache[run_id] = time.perf_counter() - s_time

    def on_llm_end(self, response: LLMResult, run_id: UUID, **kwargs):
        # AIMessage에 TTFT 메트릭 저장
        if not (message := pop_message_from_generations(response.generations)):
            return

        if not (ttft := self.ttft_cache.pop(run_id, None)):
            return

        message.additional_kwargs['ttft'] = ttft

def pop_message_from_generations(response):
    """LLMResult에서 AIMessage 추출"""
    if isinstance(response, list):
        if response:
            return pop_message_from_generations(response[0])
    elif isinstance(response, ChatGeneration) and isinstance(response.message, AIMessage):
        return response.message
```

### Agent에서 TTFT Callback 사용하기

```python
from uuid import uuid4

thread_id = str(uuid4())

for message, metadata in agent.stream(
    {"messages": [HumanMessage(content="안녕, 20312 * 231923 결과값 알려줘")]},
    config={
        "configurable": {"thread_id": thread_id},
        "callbacks": [TTFTCallbackHandler()]
    },
    stream_mode="messages"
):
    pass

# 저장된 메트릭 확인
state = agent.get_state(config={"configurable": {"thread_id": thread_id}}).values

for message in state['messages']:
    message.pretty_print()
    if 'ttft' in message.additional_kwargs:
        print(f"=> 첫 토큰시간(ttft): {message.additional_kwargs['ttft']:.5f}초")
```

### 실행 결과

![TTFT 측정 결과](./misc/ttft-result.png)

위 결과를 보면 각 AI 응답마다 첫 토큰 시간이 `additional_kwargs`에 저장되어 있는 것을 확인할 수 있습니다. 첫 번째 응답은 약 1.65초, 두 번째 응답은 약 0.60초가 걸렸습니다.

## 예제 2: 처리 시간(Elapsed Time) 측정하기

전체 처리 시간을 측정하면 어느 단계에서 병목이 발생하는지 파악할 수 있습니다. 단순히 LLM의 메시지 뿐만 아니라, Tool의 처리 시간도 중요한 병목이 될 수 있습니다. 예를 들면, RAG / SQL Agent / Websearch 등도 우리는 성능을 모니터링 해야 하기 때문에, Tool Message에도 함께 측정하도록 구성해보겠습니다.

### Elapsed Time Callback Handler 구현

```python
from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.messages import ToolMessage
from typing import Any
from uuid import UUID
import time

class ElapsedTimeCallbackHandler(BaseCallbackHandler):
    """각 메시지의 처리시간을 측정하는 Callback"""
    
    def __init__(self):
        self.start_cache = {}

    def on_llm_start(self, serialized, prompts, run_id: UUID, **kwargs):
        self.start_cache[run_id] = time.perf_counter()

    def on_llm_end(self, response: LLMResult, run_id: UUID, **kwargs):
        if not (message := pop_message_from_generations(response.generations)):
            return

        if not (s_time := self.start_cache.pop(run_id, None)):
            return

        message.additional_kwargs['elapsed_time'] = time.perf_counter() - s_time

    def on_tool_start(
        self,
        serialized: dict[str, Any],
        input_str: str,
        *,
        run_id: UUID,
        **kwargs,
    ):
        self.start_cache[run_id] = time.perf_counter()

    def on_tool_end(
        self,
        output: Any,
        *,
        run_id: UUID,
        **kwargs,
    ) -> Any:
        if not isinstance(output, ToolMessage):
            return

        if not (s_time := self.start_cache.pop(run_id, None)):
            return
            
        if output.additional_kwargs is None:
            output.additional_kwargs = {"elapsed_time": time.perf_counter() - s_time}
        else:
            output.additional_kwargs['elapsed_time'] = time.perf_counter() - s_time
```

### Agent에서 Elapsed Time Callback 사용하기

```python
thread_id = str(uuid4())

for message, metadata in agent.stream(
    {"messages": [HumanMessage(content="안녕, 20312 * 231923 결과값 알려줘")]},
    config={
        "configurable": {"thread_id": thread_id},
        "callbacks": [ElapsedTimeCallbackHandler()]
    },
    stream_mode="messages"
):
    pass

state = agent.get_state(config={"configurable": {"thread_id": thread_id}}).values

for message in state['messages']:
    message.pretty_print()
    if 'elapsed_time' in message.additional_kwargs:
        print(f"=> 소요시간(elapsed_time): {message.additional_kwargs['elapsed_time']:.5f}초")
```

### 실행 결과

![Elapsed Time 측정 결과](./misc/elapsed-time-result.png)

결과를 보면:
- 첫 번째 AI 응답(Tool 호출): 0.94초
- Tool 실행(calculate): 0.00044초 (매우 빠름)
- 두 번째 AI 응답(최종 답변): 1.19초

Tool 실행 시간이 매우 짧은 반면, LLM 응답 생성 시간이 대부분을 차지한다는 것을 알 수 있습니다.

## 비동기(Async) 환경 지원

실제 서비스에서는 비동기 처리가 필수적입니다. 비동기 환경을 위한 Callback도 동일한 방식으로 구현할 수 있습니다. 이 때 각 메서드에 async 선언만 하면 됩니다.

```python
class AsyncTTFTCallbackHandler(AsyncBaseCallbackHandler):
    """비동기 TTFT Callback"""
    
    def __init__(self):
        self.start_cache = {}
        self.ttft_cache = {}

    async def on_llm_start(self, serialized, prompts, run_id: UUID, **kwargs):
        self.start_cache[run_id] = time.perf_counter()

    async def on_llm_new_token(self, token: str, run_id: UUID, **kwargs):
        if s_time := self.start_cache.pop(run_id, None):
            self.ttft_cache[run_id] = time.perf_counter() - s_time

    async def on_llm_end(self, response: LLMResult, run_id: UUID, **kwargs):
        if not (message := pop_message_from_generations(response.generations)):
            return

        if not (ttft := self.ttft_cache.pop(run_id, None)):
            return

        message.additional_kwargs['ttft'] = ttft
```

비동기 Callback은 `agent.astream()`과 함께 사용하면 됩니다.

## 주의사항

### 1. stream_mode="messages"에서만 동작

위 Callback들은 `stream_mode="messages"`일 때만 제대로 동작합니다. 이는 메시지 단위로 이벤트가 발생하기 때문입니다.

```python
# ✅ 올바른 사용
agent.stream({...}, config={...}, stream_mode="messages")

# ❌ 동작하지 않음
agent.stream({...}, config={...}, stream_mode="values")
```

### 2. Checkpoint에 자동 저장됨

`additional_kwargs`에 저장된 메트릭은 Checkpoint에 함께 저장됩니다. 따라서 나중에 대화 기록을 조회할 때도 메트릭 정보를 확인할 수 있습니다.

### 3. 메모리 관리

`run_id`를 키로 사용하는 캐시를 관리할 때, 메모리 누수가 발생하지 않도록 주의해야 합니다. 위 예제에서는 `pop()`을 사용하여 사용한 데이터를 즉시 제거합니다.

## 어떻게 실제 시스템에서 활용했나?

저희는 이러한 Callback Handler들을 조합하여 메트릭 수집 시스템을 구축했습니다:

### 3. 대시보드 구성

수집된 메트릭을 기반으로 Grafana 대시보드를 구성하여:
- 평균 TTFT 추이
- P95/P99 응답 시간
- Tool별 실행 시간 분포
- 시간대별 토큰 사용량

등을 모니터링하고 있습니다.

## 마치며

Langgraph의 Callback 시스템을 활용하면 Agent의 다양한 메트릭을 쉽게 수집할 수 있습니다. 이를 통해:

1. **사용자 경험 개선**: TTFT를 모니터링하여 응답 속도 최적화
2. **비용 최적화**: 토큰 사용량을 분석하여 불필요한 비용 절감
3. **병목 지점 파악**: 처리 시간 분석으로 성능 개선 포인트 발견

Langgraph의 Message에 담으면 이후 대시보드 구현할 때에도, langgraph의 checkpoint를 통해 대화 로그와 함께 종합적으로 파악할 수 있습니다.