import json
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

from typing import TypedDict, List

from langgraph.graph import StateGraph, START, END, MessagesState
from langgraph.types import interrupt, Command
from langgraph.checkpoint.memory import MemorySaver

from langchain_core.documents import Document
from langchain_core.messages import RemoveMessage
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_community.vectorstores import FAISS

# 1. LLM 및 임베딩 설정
llm = ChatOpenAI(
    model="gpt-4o-mini",
    temperature=0
)
embeddings = OpenAIEmbeddings()

# Local synthetic announcements; replace only with documents you may share.
data_path = Path(__file__).parent / "examples" / "announcements.json"
records = json.loads(data_path.read_text(encoding="utf-8"))
ntis_docs = [Document(page_content=row["text"], metadata={"source": row["id"]}) for row in records]
if not ntis_docs:
    raise ValueError("No documents to index")
vectorstore = FAISS.from_documents(ntis_docs, embeddings)

# 4. State 정의
class ChatState(MessagesState):
    query: str
    documents: List[Document]
    answer: str
    approved: bool
    feedback: str

# 5. 노드들 정의

# (A) Query 추출 노드
def make_query(state: ChatState):
    last_user_message = state["messages"][-1].content
    return {"query": last_user_message}

# (B) Retrieval Subgraph 정의
class RetrievalState(TypedDict):
    query: str
    documents: List[Document]

def retrieve_documents(state: RetrievalState):
    query_str = state["query"]
    docs = vectorstore.similarity_search(query_str, k=3)
    return {"documents": docs}

retrieval_builder = StateGraph(RetrievalState)
retrieval_builder.add_node("retrieve", retrieve_documents)
retrieval_builder.add_edge(START, "retrieve")
retrieval_builder.add_edge("retrieve", END)
retrieval_graph = retrieval_builder.compile()

# (C) Generation Subgraph 정의
class GenerationState(TypedDict):
    query: str
    documents: List[Document]
    answer: str
    feedback: str

def generate_answer(state: GenerationState):
    context = "\n\n".join(
        f"[문서 {i+1}] {doc.page_content}"
        for i, doc in enumerate(state["documents"])
    )
    user_query = state["query"]
    user_feedback = state.get("feedback", "")
    
    if user_feedback:
        prompt = f"""사용자의 질문과 제공된 NTIS 문서들을 기반으로 작성한 이전 답변에 대해 피드백이 들어왔습니다.
피드백 사항을 반드시 반영하여 수정된 고품질의 답변을 새로 작성해 주세요.

[질문]
{user_query}

[참고 문서]
{context}

[사용자 피드백]
{user_feedback}

수정된 답변:"""
    else:
        prompt = f"""다음 제공된 NTIS 국책과제 공고 문서 정보들을 바탕으로 사용자의 질문에 친절하고 정확하게 답변해 주세요.
문서에 적혀있는 정보(공고명, 부처명, 일정 등)를 최대한 구체적으로 언급하세요.

[질문]
{user_query}

[참고 문서]
{context}

답변:"""

    response = llm.invoke(prompt)
    return {"answer": response.content}

generation_builder = StateGraph(GenerationState)
generation_builder.add_node("generate", generate_answer)
generation_builder.add_edge(START, "generate")
generation_builder.add_edge("generate", END)
generation_graph = generation_builder.compile()

# (D) Memory Subgraph 정의
class MemoryState(MessagesState):
    pass

def manage_memory(state: MemoryState):
    messages = state["messages"]
    if len(messages) > 10:
        to_delete = messages[:-10]
        remove_commands = [RemoveMessage(id=msg.id) for msg in to_delete if msg.id is not None]
        return {"messages": remove_commands}
    return {"messages": []}

memory_builder = StateGraph(MemoryState)
memory_builder.add_node("trim_memory", manage_memory)
memory_builder.add_edge(START, "trim_memory")
memory_builder.add_edge("trim_memory", END)
memory_graph = memory_builder.compile()

# (E) Approval Node (HITL)
def request_approval(state: ChatState):
    result = interrupt({
        "question": "생성된 NTIS 답변을 승인하시겠습니까?",
        "answer": state["answer"],
        "options": ["승인", "반려"],
        "message": "반려 시 피드백이나 수정 요청사항을 작성해 주세요."
    })
    return {"feedback": result}

# (F) Feedback 처리 노드
def process_feedback(state: ChatState):
    raw_feedback = state["feedback"]
    if str(raw_feedback).strip() == "approve":
        return {"approved": True, "feedback": ""}
    return {"approved": False, "feedback": str(raw_feedback)}

# (G) Approval Router
def approval_router(state: ChatState):
    if state["approved"]:
        return "approved"
    return "retry"

# 6. 부모 그래프 구성 및 컴파일
builder = StateGraph(ChatState)
builder.add_node("memory", memory_graph)
builder.add_node("query", make_query)
builder.add_node("retrieval", retrieval_graph)
builder.add_node("generation", generation_graph)
builder.add_node("approval", request_approval)
builder.add_node("feedback", process_feedback)

builder.add_edge(START, "memory")
builder.add_edge("memory", "query")
builder.add_edge("query", "retrieval")
builder.add_edge("retrieval", "generation")
builder.add_edge("generation", "approval")
builder.add_edge("approval", "feedback")

builder.add_conditional_edges(
    "feedback",
    approval_router,
    {
        "approved": END,
        "retry": "generation"
    }
)

# 메모리 체크포인터 포함 컴파일
memory_saver = MemorySaver()
graph = builder.compile(checkpointer=memory_saver)
