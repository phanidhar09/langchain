from dotenv import load_dotenv
load_dotenv()

from langchain_groq import ChatGroq
from langchain_core.messages import HumanMessage, AIMessage, ToolMessage, SystemMessage

MAX_ITERATIONS = 10


def get_product_price(product: str) -> float:
    print(f">> Executing get_product_price(product='{product}')")
    prices = {"laptop": 1199.99, "airpods": 179.99, "iphone": 1099.99}
    return prices.get(product.lower(), 0)


def apply_discount(price: float, coupon_type: str) -> float:
    print(f">> Applying Discount (price={price}, coupon_type='{coupon_type}')")
    discount_percentages = {"type1": 10, "type2": 15, "type3": 20}
    discount = discount_percentages.get(coupon_type, 0)
    return round(price * (1 - discount / 100), 2)

tools_dict = {
    "get_product_price": get_product_price,
    "apply_discount": apply_discount
}

TOOL_SCHEMAS = [
    {
        "type": "function",
        "function": {
            "name": "get_product_price",
            "description": "Get product price",
            "parameters": {
                "type": "object",
                "properties": {
                    "product": {"type": "string"}
                },
                "required": ["product"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "apply_discount",
            "description": "Apply discount on price",
            "parameters": {
                "type": "object",
                "properties": {
                    "price": {"type": "number"},
                    "coupon_type": {"type": "string"}
                },
                "required": ["price", "coupon_type"]
            }
        }
    }
]


def get_tool_description(tools_dict: dict):
    descriptions =[]
    for tool_name, tool_fun in tools_dict.items():
        fun = getattr(tool_fun,"-wrapped--", tool_fun)



def run_agent(question: str):

    llm = ChatGroq(
        model="llama-3.3-70b-versatile",
        temperature=0
    )

    print(f"question: {question}")

    messages = [
        {
            "role": "system",
            "content": """You are a strict shopping assistant.

You MUST:
- Use tools to get product price
- Then apply discount
- Never guess values
- Always return final price
"""
        },
        {
            "role": "user",
            "content": question
        }
    ]

    for iteration in range(1, MAX_ITERATIONS + 1):
        print(f">> Iteration {iteration} >>")

        response = llm.invoke(
            messages,
            tools=TOOL_SCHEMAS
        )

        ai_msg = response

        if not ai_msg.tool_calls:
            print(f"\nFinal Answer: {ai_msg.content}")
            return ai_msg.content

        messages.append(ai_msg)

        for tool_call in ai_msg.tool_calls:
            tool_name = tool_call["name"]
            tool_args = tool_call["args"]
            tool_id = tool_call["id"]

            print(f"Tool selected: {tool_name}, args: {tool_args}")

            tool_fn = tools_dict.get(tool_name)

            if not tool_fn:
                raise ValueError(f"Tool {tool_name} not found")

            observation = tool_fn(**tool_args)

            print(f"Tool observation: {observation}")

            messages.append({
                "role": "tool",
                "tool_call_id": tool_id,
                "content": str(observation)
            })


if __name__ == "__main__":
    print("Raw JSON ReAct Agent\n")
    run_agent("What is the price of iphone after applying type2 coupon")