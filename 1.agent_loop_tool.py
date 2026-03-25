from dotenv import load_dotenv

load_dotenv()

from langchain.chat_models import init_chat_model
from langchain.tools import tool
from langchain_core.messages import HumanMessage,AIMessage,ToolMessage,SystemMessage
from langchain_groq import ChatGroq

MAX_ITERATIONS= 10
MODEL= "qwen3.5:0.8b"

#tools (langchain)
@tool
def get_product_price(product:str)-> float:
    "Look for the price of the product"
    print(f">> Executing get_product_price(product='{product}')")
    prices ={"laptop": 1199.99, "Airpods": 179.99, "iphone": 1099.99}
    return prices.get(product,0)

@tool
def apply_discount(price:float, coupon_type:str)->float:
    "Apply the discount for the product using the coupon types and give the after price"
    print(f"Applying Discount w.r.t(price={price},coupon_type='{coupon_type}')")
    discount_percentages={"type1": 10, "type2": 15, "type3":20}
    discount= discount_percentages.get(coupon_type,0)
    return round(price *(1- discount/100),2)

#Agent loop

def run_agent(question:str):
    tools= [get_product_price,apply_discount]
    tools_dict = {t.name:t for t in tools}

    llm = ChatGroq(model="llama-3.3-70b-versatile",temperature=0)
    llm_with_tools= llm.bind_tools(tools)

    print(f"question:{question}")

    messages = [
        SystemMessage(content="You are shopping assistant, you have all the acess to the catalog" \
        "Strict Rules you must follow: dont ever guess the discount or product price" \
        "only mention the discount after viewing the product" \
        "mention all the discounts and show final price"),
        HumanMessage(content=question)
    ]

    for iteration in range(1,MAX_ITERATIONS+1):
        print(f">>{iteration}>>")
        ai_message= llm_with_tools.invoke(messages)

        tool_calls= ai_message.tool_calls

        if not tool_calls:
            print(f"\n Final Answer:{ai_message.content}")
            return ai_message.content
        
        messages.append(ai_message)

        for tool_call in tool_calls:
            tool_name = tool_call.get("name")
            tool_args = tool_call.get("args", {})
            tool_id = tool_call.get("id")
            print(f"tool selected {tool_name} with args:{tool_args}")
            
            tool_to_use = tools_dict.get(tool_name)
            if tool_to_use is None:
                raise ValueError(f"error in finding tool to use")
            observation = tool_to_use.invoke(tool_args)
            print(f"Tool observation: {observation}")

            messages.append(
                ToolMessage(
                    content=str(observation),
                    tool_call_id=tool_id
                )
            )
            print(f"tool call id {tool_id}")
        



if __name__ == "__main__":
    print("Agent loop with tools")
    print()
    result= run_agent("What is the price of iphone17 after applying type2 coupon")

    