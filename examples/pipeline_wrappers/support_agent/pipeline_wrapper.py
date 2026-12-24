"""Serve one backend Haystack Agent across REST, OpenAI chat, MCP, and A2A."""

import os
from collections.abc import AsyncGenerator

from haystack.components.agents import Agent
from haystack.components.generators.chat import OpenAIResponsesChatGenerator
from haystack.dataclasses import ChatMessage
from haystack.tools import tool

from hayhooks import BasePipelineWrapper, stream_agent_chat

ORDERS = {
    "4821": "Order #4821: Ceramic Desk Lamp ($140), delivered yesterday, status: delivered.",
    "4822": "Order #4822: Linen Shade ($45), status: in transit (ETA tomorrow).",
}

POLICIES = {
    "damaged": "Damaged items reported within 30 days qualify for a free replacement or full refund.",
    "refund": "Refunds up to $100 are automatic; refunds over $100 require manager review.",
    "shipping": "Standard shipping takes 3-5 business days; express shipping is 1-2 business days.",
}


@tool
def lookup_order(order_id: str) -> str:
    """Look up an order by its numeric ID (for example, '4821')."""
    return ORDERS.get(order_id.lstrip("#"), f"Order {order_id!r} not found.")


@tool
def search_policy(topic: str) -> str:
    """Search store support policies by topic ('damaged', 'refund', or 'shipping')."""
    query = topic.lower()
    matches = [text for key, text in POLICIES.items() if key in query or query in text.lower()]
    return "\n".join(matches) if matches else "No matching policy found."


class PipelineWrapper(BasePipelineWrapper):
    a2a_card = {
        "name": "support_agent",
        "description": "Looks up customer orders and store support policies.",
        "version": "1.0.0",
        "skills": [
            {
                "id": "order_support",
                "name": "Order & Policy Support",
                "description": "Answer order status and refund/shipping policy questions.",
                "tags": ["support", "orders"],
                "examples": ["Order #4821 arrived damaged. What are my options?"],
            }
        ],
    }

    def setup(self) -> None:
        model = os.getenv("EXAMPLE_AGENT_MODEL", "gpt-4o-mini")
        self.pipeline = Agent(
            chat_generator=OpenAIResponsesChatGenerator(model=model),
            tools=[lookup_order, search_policy],
            system_prompt="Use lookup_order and search_policy to answer customer support questions concisely.",
            max_agent_steps=6,
        )

    async def run_api_async(self, question: str) -> str:
        """Answer a customer support question using order and policy tools."""
        result = await self.pipeline.run_async(messages=[ChatMessage.from_user(question)])
        return result["last_message"].text

    async def run_chat_completion_async(self, model: str, messages: list[dict], body: dict) -> AsyncGenerator:
        del model, body
        chat_messages = [ChatMessage.from_openai_dict_format(m) for m in messages]
        return stream_agent_chat(self.pipeline, chat_messages)
