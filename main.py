import os

from dotenv import load_dotenv

load_dotenv()

from langchain_core.prompts import PromptTemplate
from langchain_groq import ChatGroq
from langchain_ollama import ChatOllama

def main():
    print("Hello from langchain-course!")
    #print(os.getenv("GROQ_API_KEY"))

    information="Virat Kohli (born 5 November 1988) is an Indian international cricketer and the " \
    "former all-format captain of the Indian national cricket team. He is a right-handed batter and occasional " \
    "right-arm medium pace bowler. Considered one of the greatest all-format batsmen in the history of cricket, " \
    "he has been nicknamed the King, the Chase Master, and the Run Machine for his skills, " \
    "records and ability to lead his team to victory. Kohli has the most centuries in ODIs and " \
    "the second-most centuries in international cricket with 85 tons across all formats. " \
    "He is also the leading run-scorer in the Indian Premier League." \
    " Kohli is the most successful Test captain of India with most wins and 3 consecutive Test mace retainments." \
    " He is the only batter to earn 900+ rating points across all 3 formats. "

    summary_template = " Summarize the given above information{information} and Provide:" \
    "1. Short summary" \
    "2. Records"  \
    
    summary_prompt_template = PromptTemplate(
        input_variables= ["information"], 
        template= summary_template
    )

    llm= ChatGroq(model= "llama-3.3-70b-versatile",
                  temperature= 0.6)
    chain= summary_prompt_template | llm
    response = chain.invoke(input= {"information":information})
    print(response.content)

    llm1 = ChatOllama(model="gemma3:270m", temperature= 0.4)
    chain1 = summary_prompt_template | llm1
    response1 = chain1.invoke(input={"information": information})
    #print(response1.content)
    

if __name__ == "__main__":
    main()
