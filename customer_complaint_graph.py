# =============================================================================
# Customer Complaint Graph for Ankith Dasu
# =============================================================================
# This LangGraph project uses the same structure as the reference mental
# wellness project, but for customer complaints.
#
# The graph:
# 1. Understands the complaint.
# 2. Runs three specialist nodes in parallel:
#    - classify complaint category
#    - classify complaint severity
#    - suggest a resolution path
# 3. Uses a decision node to choose whether the complaint should be handled
#    by normal support or escalated.
# 4. Routes to either a standard customer response or an escalation response.
#
# HOW TO RUN:
#   python customer_complaint_graph.py
#
# REQUIREMENTS:
#   - langgraph
#   - langchain-openai
#   - python-dotenv
#   - pydantic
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


class ComplaintState(BaseModel):
    complaint_text: str = ""
    complaint_category: str = ""
    complaint_severity: str = ""
    resolution_path: str = ""
    needs_escalation: bool = False
    decision_reason: str = ""
    final_response: str = ""
    messages: Annotated[list, operator.add] = []


llm = ChatOpenAI(model="gpt-4o-mini", temperature=0.7)


def understand_complaint(state: ComplaintState) -> dict:
    response = llm.invoke(
        f"You are a customer support intake assistant. "
        f"A customer complaint was submitted: '{state.complaint_text}'. "
        f"Acknowledge the complaint and summarize it in 1-2 sentences. "
        f"Return only the acknowledgement and summary."
    )
    return {
        "messages": [f"[understand_complaint] {response.content}"]
    }


def classify_complaint_category(state: ComplaintState) -> dict:
    response = llm.invoke(
        f"You are a customer complaint classification specialist. "
        f"Classify the following complaint into one clear category: "
        f"Product Issue, Service Issue, Billing Issue, Delivery Issue, or Other. "
        f"Use only one category word or phrase. Complaint: '{state.complaint_text}'."
    )
    return {
        "complaint_category": response.content.strip(),
        "messages": ["[classify_complaint_category] Done"]
    }


def classify_complaint_severity(state: ComplaintState) -> dict:
    response = llm.invoke(
        f"You are a complaint severity assessor. "
        f"Review this customer complaint and determine how urgent or severe it is. "
        f"Choose one of: LOW, MEDIUM, or HIGH. "
        f"Respond with only the severity word. Complaint: '{state.complaint_text}'."
    )
    return {
        "complaint_severity": response.content.strip(),
        "messages": ["[classify_complaint_severity] Done"]
    }


def suggest_resolution_path(state: ComplaintState) -> dict:
    response = llm.invoke(
        f"You are a support resolution planner. "
        f"Based on this customer complaint, suggest the best next steps for resolution. "
        f"Include the first action the support team should take and a short plan. "
        f"Complaint: '{state.complaint_text}'."
    )
    return {
        "resolution_path": response.content.strip(),
        "messages": ["[suggest_resolution_path] Done"]
    }


def decide_support_route(state: ComplaintState) -> dict:
    response = llm.invoke(
        f"You are a support triage decision system. "
        f"The complaint category is: {state.complaint_category}. "
        f"The severity is: {state.complaint_severity}. "
        f"The suggested resolution path is: {state.resolution_path}. "
        f"Decide whether this complaint should be handled by normal support or escalated. "
        f"Respond strictly in this JSON format with no extra text:\n"
        f'{{"needs_escalation": true/false, "reason": "one sentence explanation"}}'
    )

    try:
        result = json.loads(response.content)
        needs_escalation = result["needs_escalation"]
        reason = result["reason"]
    except (json.JSONDecodeError, KeyError):
        needs_escalation = False
        reason = "Could not parse decision, defaulting to normal support."

    return {
        "needs_escalation": needs_escalation,
        "decision_reason": reason,
        "messages": [f"[decide_support_route] escalation={needs_escalation}"]
    }


def standard_customer_response(state: ComplaintState) -> dict:
    response = llm.invoke(
        f"You are a courteous customer support representative. "
        f"A customer submitted this complaint: '{state.complaint_text}'. "
        f"Category: {state.complaint_category}. Severity: {state.complaint_severity}. "
        f"Resolution plan: {state.resolution_path}. "
        f"Write a professional customer response confirming the issue, explaining the next steps, "
        f"and assuring them it will be handled by the normal support team. Keep it friendly and concise."
    )
    return {
        "final_response": f"STANDARD CUSTOMER RESPONSE\n{'='*30}\n{response.content}",
        "messages": ["[standard_customer_response] Generated response"]
    }


def escalation_response(state: ComplaintState) -> dict:
    response = llm.invoke(
        f"You are a senior support specialist drafting an escalation response. "
        f"A customer complaint has been flagged for escalation. "
        f"Complaint: '{state.complaint_text}'. "
        f"Category: {state.complaint_category}. Severity: {state.complaint_severity}. "
        f"Resolution path: {state.resolution_path}. "
        f"Write a clear escalation message that acknowledges the urgency, explains that the issue "
        f"will be escalated to the appropriate team, and sets the customer expectation for next steps."
    )
    return {
        "final_response": f"ESCALATION RESPONSE\n{'='*30}\n{response.content}",
        "messages": ["[escalation_response] Generated response"]
    }


def route_after_decision(state: ComplaintState) -> str:
    if state.needs_escalation:
        return "escalation"
    return "standard"


graph = StateGraph(ComplaintState)

graph.add_node("understand_complaint", understand_complaint)
graph.add_node("classify_complaint_category", classify_complaint_category)
graph.add_node("classify_complaint_severity", classify_complaint_severity)
graph.add_node("suggest_resolution_path", suggest_resolution_path)
graph.add_node("decide_support_route", decide_support_route)
graph.add_node("standard_customer_response", standard_customer_response)
graph.add_node("escalation_response", escalation_response)

graph.add_edge(START, "understand_complaint")

graph.add_edge("understand_complaint", "classify_complaint_category")
graph.add_edge("understand_complaint", "classify_complaint_severity")
graph.add_edge("understand_complaint", "suggest_resolution_path")

graph.add_edge("classify_complaint_category", "decide_support_route")
graph.add_edge("classify_complaint_severity", "decide_support_route")
graph.add_edge("suggest_resolution_path", "decide_support_route")

graph.add_conditional_edges(
    "decide_support_route",
    route_after_decision,
    {
        "standard": "standard_customer_response",
        "escalation": "escalation_response",
    },
)

graph.add_edge("standard_customer_response", END)
graph.add_edge("escalation_response", END)

app = graph.compile()


def run_complaint_graph(complaint_text: str):
    print("=" * 55)
    print("  CUSTOMER COMPLAINT HANDLING GRAPH")
    print(f"  Complaint: \"{complaint_text}\"")
    print("=" * 55)

    result = app.invoke({
        "complaint_text": complaint_text,
        "messages": [],
    })

    print("\n" + "=" * 55)
    print("  FINAL CUSTOMER RESPONSE")
    print("=" * 55)
    print(f"\n{result['final_response']}")

    print("\n" + "-" * 55)
    print("  MESSAGE LOG")
    print("-" * 55)
    for msg in result["messages"]:
        print(f"  {msg}")

    return result


if __name__ == "__main__":
    print("=" * 55)
    print("  CUSTOMER COMPLAINT HANDLING GRAPH")
    print("=" * 55)
    print()
    print("  Tell me about the customer complaint and I'll classify the issue, severity, and response path.")
    print("  Type 'quit' to exit.")
    print()

    while True:
        complaint_text = input("  Customer complaint > ").strip()
        if complaint_text.lower() == "quit":
            break
        if not complaint_text:
            print("  Please enter a complaint or type 'quit' to exit.")
            continue

        run_complaint_graph(complaint_text)
        print()
