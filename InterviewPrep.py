# =============================================================================
# Interview Pre Suggester -- A LangGraph Learning Project
# =============================================================================
#
# This project teaches you how LangGraph works by building an interview preparation
# assistant that suggests personalized strategies.
#
# WHAT THIS DOES:
# A user enters the role they are interviewing for and how prepared they are feel 
# (e.g. " have a senior backend engineer interview tomorrow and I feel underprepared"). 
# The system runs 3 suggestion engines in PARALLEL 
# (one suggests technical topics to review, 
# one suggests behavioral story prompts, 
# one suggests confidence-building habits), A decision node reads all three outputs and 
# the user's urgency level, then routes to either 
# a Quick Prep path (1-hour focused drill — just the top 3 gaps) or 
# a Deep Prep path (a structured 3-hour study plan with timed blocks for each area). 
# The state carries the job role, urgency level, all three specialist suggestions, 
# and the final personalized prep plan — mirroring InterviewPrepState exactly, 
# with technical_suggestion, behavioral_suggestion, confidence_suggestion, needs_deep_prep, and final_plan fields..
#
# LANGGRAPH CONCEPTS COVERED:
# 1. State Management (Pydantic) -- user feeling flows through the graph
# 2. Nodes -- each function does one job (suggest Tech topics, behavioral stories, confidence-building)
# 3. Parallel Execution -- 3 suggestion nodes run at the same time
# 4. Fan-in -- waiting for all 3 suggestions before picking the best
# 5. Conditional Edges -- routing to quick vs deep based on severity
# 6. Graph Compilation -- turning the graph definition into a runnable app
#
# GRAPH STRUCTURE:
#
#   START
#     |
#   understand_mood
#     |
#     +---> suggest_technical --------+
#     |                               |
#     +---> suggest_behavioral ------+---> pick_best_practice
#     |                               |         |
#     +---> suggest_confidence ---------+    (conditional)
#                                        /          \
#                                   quick?         deep?
#                                     |               |
#                               quick_practice   deep_practice
#                                     |               |
#                                    END             END
#
# HOW TO RUN:
#   python InterviewPrep.py
#
# DEPENDENCIES (same as requirements.txt):
#   langgraph, langchain-openai, python-dotenv, pydantic
#
# =============================================================================

import sys
import operator
import json
from typing import Annotated

from dotenv import load_dotenv
from pydantic import BaseModel
from langchain_openai import ChatOpenAI
from langgraph.graph import StateGraph, START, END

sys.stdout.reconfigure(encoding="utf-8")
load_dotenv()


class InterviewPrepState(BaseModel):
    user_RoleAndPrepared: str = ""
    technical_suggestion: str = ""
    behavioral_suggestion: str = ""
    confidence_suggestion: str = ""
    needs_deep_session: bool = False
    practice_reason: str = ""
    final_suggestion: str = ""
    messages: Annotated[list, operator.add] = []


llm = ChatOpenAI(model="gpt-4o-mini", temperature=0.7)


def understand_mood(state: InterviewPrepState) -> dict:
    response = llm.invoke(
        f"You are a Interview Prep coach or mentor. "
        f"A user says: '{state.user_RoleAndPrepared}'. "
        f"Acknowledge their feeling warmly in 1-2 sentences. "
    )
    return {
        "messages": [f"[understand_mood] {response.content}"]
    }


def suggest_technical(state: InterviewPrepState) -> dict:
    response = llm.invoke(
        f"You are a technical interview prep specialist. "
        f"The user feels: '{state.user_RoleAndPrepared}'. "
        f"Suggest ONE specific technical topic or concept they should review. "
        f"Include a brief explanation and a practical example. "
        f"Keep it under 5 sentences."
    )
    return {
        "technical_suggestion": response.content,
        "messages": [f"[suggest_technical] Done"]
    }


def suggest_behavioral(state: InterviewPrepState) -> dict:
    response = llm.invoke(
        f"You are a behavioral interview prep specialist. "
        f"The user feels: '{state.user_RoleAndPrepared}'. "
        f"Suggest ONE specific behavioral question or scenario they should prepare for. "
        f"Include a brief explanation and a practical example. "
        f"Keep it under 5 sentences."
    )
    return {
        "behavioral_suggestion": response.content,
        "messages": [f"[suggest_behavioral] Done"]
    }


def suggest_confidence(state: InterviewPrepState) -> dict:
    response = llm.invoke(
        f"You are a confidence and self-esteem coach. "
        f"The user feels: '{state.user_RoleAndPrepared}'. "
        f"Suggest ONE specific way they can build confidence for their interview. "
        f"Include a brief explanation and a practical example. "
        f"Keep it under 5 sentences."
    )
    return {
        "confidence_suggestion": response.content,
        "messages": [f"[suggest_confidence] Done"]
    }


def pick_best_practice(state: InterviewPrepState) -> dict:
    response = llm.invoke(
        f"You are an interview prep decision system. The user feels: '{state.user_RoleAndPrepared}'.\n\n"
        f"Here are three suggestions from specialists:\n\n"
        f"TECHNICAL:\n{state.technical_suggestion}\n\n"
        f"BEHAVIORAL:\n{state.behavioral_suggestion}\n\n"
        f"CONFIDENCE:\n{state.confidence_suggestion}\n\n"
        f"Decide: does this person need a QUICK practice (under 1 hour, for quick preparation) "
        f"or a DEEP session (2-3 Hours, for high low prepared)?\n\n"
        f"Reply STRICTLY in this JSON format (no other text):\n"
        f'{{"needs_deep_session": true/false, "reason": "one sentence explanation"}}'
    )
    try:
        result = json.loads(response.content)
        needs_deep = result["needs_deep_session"]
        reason = result["reason"]
    except (json.JSONDecodeError, KeyError):
        needs_deep = False
        reason = "Could not parse decision, defaulting to quick practice."

    return {
        "needs_deep_session": needs_deep,
        "practice_reason": reason,
        "messages": [f"[pick_best_practice] deep_session={needs_deep}"]
    }


def quick_practice(state: InterviewPrepState) -> dict:
    response = llm.invoke(
        f"You are a friendly interview prep coach. The user feels: '{state.user_RoleAndPrepared}'.\n\n"
        f"Below are the specialist suggestions, that combines the best elements:\n\n"
        f"TECHNICAL: {state.technical_suggestion}\n"
        f"BEHAVIORAL: {state.behavioral_suggestion}\n"
        f"CONFIDENCE: {state.confidence_suggestion}\n\n"
        f"Format it as a simple numbered list of steps. "
        f"Provide easy to follow instructions for a QUICK PRACTICE session that can be done under 1 hour. "
    )
    return {
        "final_suggestion": f"QUICK INTERVIEW PREP PRACTICE (under 1 hour)\n{'='*45}\n{response.content}",
        "messages": [f"[quick_practice] Generated quick practice"]
    }


def deep_practice(state: InterviewPrepState) -> dict:
    response = llm.invoke(
        f"You are a interview prep coach. The user feels: '{state.user_RoleAndPrepared}'.\n\n"
        f"Based on these specialist suggestions, create a DEEPER session (2-3 Hours) "
        f"that thoughtfully combines all three approaches:\n\n"
        f"TECHNICAL: {state.technical_suggestion}\n"
        f"BEHAVIORAL: {state.behavioral_suggestion}\n"
        f"CONFIDENCE: {state.confidence_suggestion}\n\n"
        f"Structure it in 3 phases: Settle (technical), Ground (behavioral), Release (confidence). "
        f"Give clear step-by-step instructions for each phase with timing. "
        f"Keep it warm and supportive. End with a kind closing message."
    )
    return {
        "final_suggestion": f"DEEP INTERVIEW PREP SESSION (2-3 Hours)\n{'='*45}\n{response.content}",
        "messages": [f"[deep_practice] Generated deep session"]
    }


def route_after_decision(state: InterviewPrepState) -> str:
    if state.needs_deep_session:
        return "deep"
    else:
        return "quick"


graph = StateGraph(InterviewPrepState)

graph.add_node("understand_mood", understand_mood)
graph.add_node("suggest_technical", suggest_technical)
graph.add_node("suggest_behavioral", suggest_behavioral)
graph.add_node("suggest_confidence", suggest_confidence)
graph.add_node("pick_best_practice", pick_best_practice)
graph.add_node("quick_practice", quick_practice)
graph.add_node("deep_practice", deep_practice)

graph.add_edge(START, "understand_mood")

graph.add_edge("understand_mood", "suggest_technical")
graph.add_edge("understand_mood", "suggest_behavioral")
graph.add_edge("understand_mood", "suggest_confidence")

graph.add_edge("suggest_technical", "pick_best_practice")
graph.add_edge("suggest_behavioral", "pick_best_practice")
graph.add_edge("suggest_confidence", "pick_best_practice")

graph.add_conditional_edges(
    "pick_best_practice",
    route_after_decision,
    {
        "quick": "quick_practice",
        "deep": "deep_practice",
    }
)

graph.add_edge("quick_practice", END)
graph.add_edge("deep_practice", END)

app = graph.compile()


def run_interview_prep_check(feeling: str):
    print("=" * 55)
    print("  INTERVIEW PREP SUGGESTER")
    print(f"  You said: \"{feeling}\"")
    print("=" * 55)

    result = app.invoke({
        "user_RoleAndPrepared": feeling,
        "messages": [],
    })

    print("\n" + "=" * 55)
    print("  YOUR PERSONALIZED INTERVIEW PREP STRATEGY")
    print("=" * 55)
    print(f"\n{result['final_suggestion']}")

    print("\n" + "-" * 55)
    print("  MESSAGE LOG")
    print("-" * 55)
    for msg in result["messages"]:
        print(f"  {msg}")

    return result


if __name__ == "__main__":
    print("\n" + "=" * 55)
    print("  INTERVIEW PREP SUGGESTER")
    print("=" * 55)
    print("\n  Tell me the role you are interviewing for and how you feel about it (e.g. \"I have a senior backend engineer interview tomorrow and I feel underprepared\").")
    print("  personalized interview prep strategy just for you.")
    print("  Type 'quit' to exit.\n")

    while True:
        feeling = input("  What is the role you are applying for and how prepared do you feel? > ").strip()

        if feeling.lower() in ("quit", "exit", "q"):
            print("\n  Take care of yourself. Goodbye!\n")
            break

        if not feeling:
            continue

        run_interview_prep_check(feeling)
        print("\n")
