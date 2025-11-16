# Langgraph Agent 개발하기 (1) 대화가 어디 갔지? LangGraph Checkpoint에서 꺼내오기

## 들어가며

Production 수준의 AI Agent를 Langgraph로 구축하면서 겪었던 어려움들을 정리해보려고 합니다. 많은 글들이 RAG나 MCP 서버와 같은 **Agent 알고리즘**에 주목할 때, 저는 서비스 구축에 필요한 실질적인 요구사항들(메트릭 수집, 어드민 페이지, Guardrail, 에러 핸들링 등)에 대해 다뤄보고자 합니다.

## Langgraph에서의 Checkpoint

Langgraph는 `Checkpoint`라는 메커니즘으로 대화 상태를 관리합니다. 간단한 인터페이스로 대화를 저장하고 불러올 수 있어, Multi-turn 대화와 같은 요구사항을 쉽게 구현할 수 있습니다.

![](./misc/langgraph-state.avif)

### Checkpointer 사용하기

Langgraph는 PostgreSQL을 기본 Persistent Layer로 제공합니다. 아래와 같이 Checkpointer를 설정할 수 있습니다.

```python
# Compile 시 checkpointer를 선언
from langgraph.checkpoint.postgres import PostgresSaver
from psycopg.rows import dict_row
from psycopg_pool import ConnectionPool

pool = ConnectionPool(
    "<DATABASE URL>",
    kwargs={
        "autocommit": True,
        "prepare_threshold": 0,
        "row_factory": dict_row,
    },
)

checkpointer = PostgresSaver(pool)
checkpointer.setup()
graph = workflow.compile(checkpointer=checkpointer)
```

이후 graph에서는 `thread_id`를 단위로 대화를 이어가거나 이전 대화 기록을 불러올 수 있습니다. 

```python
# (1) thread_id를 지정하여 대화 저장
config = {"configurable": {"thread_id": "1"}}
graph.invoke({
    "messages": [HumanMessage("안녕 반가워")]
}, config=config)

# (2) thread_id로 이전 대화 기록(state) 불러오기
config = {"configurable": {"thread_id": "1"}}
graph.get_state(config)
```

### Langgraph Checkpoint의 문제점: msgpack으로 인코딩된 데이터

Langgraph로 서비스를 구축하다 보면, 관리자 페이지 구현 시 어려움을 겪게 됩니다. 예를 들어 `사용자 대화 기록 조회` 기능을 구현한다고 가정해봅시다. 

데이터베이스를 확인하면, Langgraph가 데이터를 바이트(Bytes) 형식으로 저장한다는 것을 알 수 있습니다.

![](./misc/database-screenshot.png)

Langgraph는 단순한 챗봇이 아닌 AI Agent를 위한 프레임워크이므로, 다양한 형태의 상태를 저장할 수 있도록 [msgpack](https://msgpack.org/)이라는 JSON-like 데이터 구조를 사용합니다. Agent의 대화 기록을 활용하려면 이 msgpack 데이터를 디코딩해야 합니다.

### Langgraph Blob 디코딩하기

Blob을 디코딩하려면 `JsonPlusSerializer`를 사용하면 됩니다. *(안타깝게도 Langgraph 문서에는 이런 내용이 잘 설명되어 있지 않아, 소스 코드를 직접 분석해야 알 수 있습니다...)*

Checkpoint 관련 테이블은 두 가지가 있습니다:
- `checkpoint_writes`: 각 처리 단계에서 변경되는 State 정보를 저장
- `checkpoint_blobs`: 전체 상태 정보를 보관 

두 테이블 모두 type과 blob 필드가 있어서, 아래와 같이 불러와서 해당 정보를 디코딩할 수 있습니다.

```python
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer

serializer = JsonPlusSerializer()

def deserialize_blob(type: str, blob: bytes):
    return serializer.loads_typed((type, blob))
```

## 예제: 간단한 ReACT Agent의 대화 정보 디코딩하기

먼저 간단한 ReACT 스타일의 AI Agent를 Langgraph로 만들어보겠습니다. 

```python
from langchain.agents import create_agent
from langchain_openai import ChatOpenAI
from langchain_core.tools import tool
from langgraph.checkpoint.postgres import PostgresSaver
from typing import Annotated, Sequence, TypedDict
from langgraph.graph.message import add_messages
from psycopg.rows import dict_row
from psycopg_pool import ConnectionPool
from langchain_core.messages import BaseMessage, AIMessage, ToolMessage, HumanMessage
import numexpr

class AgentState(TypedDict):
    messages: Annotated[Sequence[BaseMessage], add_messages]

pool = ConnectionPool(
    "postgres://testuser:testpass@localhost:5432/checkpoints",
    kwargs={
        "autocommit": True,
        "prepare_threshold": 0,
        "row_factory": dict_row,
    },
)

checkpointer = PostgresSaver(pool)
# 테이블 생성이 필요하다면 아래를 호출합니다.
# checkpointer.setup()    

@tool(parse_docstring=True)
def calculate(expr: str) -> str:
    """A single-line mathematical expression to evaluate. For example: '37593 * 67' or '37593**(1/5)'

    Args:
        expr: a string forming an expression, like "2*12+3*15".
    """
    return str(numexpr.evaluate(expr))

agent = create_agent(
    model=ChatOpenAI(model="gpt-4.1-mini"),
    tools=[calculate],
    state_schema=AgentState,
    checkpointer=checkpointer
)
```

### Agent 실행 및 메시지 확인

invoke 함수를 통해 Agent를 실행하면, (HumanMessage → AIMessage → ToolMessage → AIMessage) 순서로 메시지가 생성됩니다. 

```python
import uuid

thread_id = str(uuid.uuid4())
print("thread_id:", thread_id)
# thread_id: 49f1a96f-e304-4ce8-ac0c-d9111a85128f

output = agent.invoke(
    {
        "messages": [HumanMessage(content="안녕, 20312 * 231923 결과값 알려줘")]
    },
    config={
        "configurable": {
            "thread_id": thread_id
        }
    }
)

for message in output['messages']:
    message.pretty_print()
```

![](./misc/messsage_examples.png)

### `checkpoint_writes`에서 데이터 불러오기

해당 `thread_id`의 데이터를 checkpoint_writes 테이블에서 가져옵니다.

```python
import psycopg

db = psycopg.connect("postgres://testuser:testpass@localhost:5432/checkpoints")

cursor = db.cursor()
result = cursor.execute(f"SELECT * FROM public.checkpoint_writes WHERE thread_id='{thread_id}';")
rows = result.fetchall()
column_names = [desc[0] for desc in cursor.description]
kv_data = [{col_name: value for col_name, value in zip(column_names, row)} for row in rows]
cursor.close()
```

가져온 데이터는 `thread_id`별로 `type`과 `blob` 필드를 포함하고 있으며, 바로 사용할 수 없는 인코딩된 형태입니다.

![](./misc/kv_data_examples.png)

### 디코딩하기

위 데이터는 다음과 같이 디코딩할 수 있습니다.

```python
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer

serializer = JsonPlusSerializer()
def deserialize_blob(type: str, blob: bytes):
    return serializer.loads_typed((type, blob))

step_messages = []

for kv in kv_data:
    if kv['channel'] == 'messages':
        # 메시지 부분만 필터링
        step_messages.append(deserialize_blob(kv['type'], kv['blob']))

for m in step_messages:
    print(m)
    print()
```

그 결과는 아래와 같이, 각 단계 별로 어떤 메시지가 쌓였는지 알 수 있습니다. 

![](./misc/deserialized-example.png)

## 어떻게 실제 시스템에서 활용했나?

저희는 `checkpoint_writes` 테이블에 postgres trigger 함수를 선언하였습니다. 해당 trigger 함수는 checkpoint_writes에 적재되면 자동으로 queue 테이블에 적재되도록 구성했습니다. 

```sql
CREATE TABLE public.checkpoint_writes_queue (
	id serial PRIMARY KEY,
	thread_id text NOT NULL,
	checkpoint_ns text DEFAULT ''::text NOT NULL,
	checkpoint_id text NOT NULL
);

CREATE OR REPLACE FUNCTION insert_to_checkpoint_writes_queue()
RETURNS TRIGGER AS $$
BEGIN
    INSERT INTO public.checkpoint_writes_queue (
        thread_id,
        checkpoint_ns,
		checkpoint_id
    ) VALUES (
        NEW.thread_id,
        NEW.checkpoint_ns,
        NEW.checkpoint_id
    );

    RETURN NEW;
END;
$$ LANGUAGE plpgsql;
```

그리고 별도의 Decoder Worker을 구현해서, 해당 queue 테이블에서 id 순서대로 하나씩 dequeue해서 위 함수를 통해 변환해서 별도의 메시지 테이블에 적재하도록 했습니다. 실제 시스템에서는 유저의 요청(HumanMessage)와 최종 AI의 응답 (AIMessage)를 Pair로 묶어서 보이도록 구현했었습니다. 이 또한 Message의 저장순서와 각 타입만 안다면 어렵지 않게 구현할 수 있습니다.