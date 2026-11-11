"""Human approval and revision loop around a retrieval agent."""
from functools import lru_cache
from typing import Literal
from uuid import uuid4

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

app = FastAPI(title="RAG Approval Agent")


@lru_cache(maxsize=1)
def get_graph():
    from graph import graph
    return graph


class StartRequest(BaseModel):
    message: str = Field(min_length=1, max_length=4000)


class ResumeRequest(BaseModel):
    thread_id: str
    action: Literal["approve", "revise"]
    feedback: str = Field(default="", max_length=4000)


def result(graph, config):
    state = graph.get_state(config)
    return {"status": "waiting_approval" if state.next else "completed",
            "thread_id": config["configurable"]["thread_id"],
            "answer": state.values.get("answer")}


@app.get("/")
def health():
    return {"status": "ok"}


@app.post("/chat/start")
def start_chat(req: StartRequest):
    from langchain_core.messages import HumanMessage
    config = {"configurable": {"thread_id": str(uuid4())}}
    try:
        graph = get_graph()
        graph.invoke({"messages": [HumanMessage(content=req.message)], "feedback": ""}, config)
        return result(graph, config)
    except Exception as exc:
        raise HTTPException(502, "Agent execution failed; check local server logs") from exc


@app.post("/chat/resume")
def resume_chat(req: ResumeRequest):
    from langgraph.types import Command
    if req.action == "revise" and not req.feedback.strip():
        raise HTTPException(422, "Feedback is required for revise")
    graph = get_graph()
    config = {"configurable": {"thread_id": req.thread_id}}
    if not graph.get_state(config).next:
        raise HTTPException(400, "This thread is not waiting for approval")
    try:
        value = "approve" if req.action == "approve" else "revise: " + req.feedback
        graph.invoke(Command(resume=value), config)
        return result(graph, config)
    except Exception as exc:
        raise HTTPException(502, "Agent execution failed; check local server logs") from exc
