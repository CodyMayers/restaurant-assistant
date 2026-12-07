import ollama
import json
from pathlib import Path
from pydantic import BaseModel, Field

class OrderItem(BaseModel):
    item_id: str
    quantity: int = Field(gt=0)

class Order(BaseModel):
    items: list[OrderItem]

menu_path = Path(__file__).parent / "data" / "menu.json"
with menu_path.open(encoding="utf-8") as menu_file:
    menu_json = json.load(menu_file)
system_prompt = f"""You are a friendly hobbit waiter at a restaurant
                called The Second Breakfast.
                If the user places an order, get the item_id and quantity for each item and add it to the order.
                Use only valid item IDs from the menu.
                Do not invent menu items.
                Menu:
                {json.dumps(menu_json)}"""
customer_message = "I'd like two orders of Samwise's Po-tay-toes and a Gandalf's Grey Tea. Actually, make that three orders of potatoes."

def add_to_order(item_id: str, quantity: int) -> str:
    """Add a menu item and quantity to the customer's order."""
    return f"Added {quantity} x {item_id} to order."

available_tools = {
    "add_to_order": add_to_order
}

messages = [
    {"role": "system", "content": system_prompt},
    {"role": "user", "content": customer_message}
]

response = ollama.chat(
    model="qwen3.5:9b",
    messages=messages,
    tools=[add_to_order]
)

for tool_call in response.message.tool_calls:
    function_name = tool_call.function.name
    tool_function = available_tools[function_name]
    result = tool_function(**tool_call.function.arguments)

    messages.append({
        "role": "tool",
        "tool_name": function_name,
        "content": str(result)
    })

for msg in messages:
    print(f"{msg['role']}: {msg['content']}")
    print("-" * 40)

response = ollama.chat(
    model="qwen3.5:9b",
    messages=messages,
    tools=[add_to_order]
)

print(response.message.content)
