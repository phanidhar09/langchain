import os

from dotenv import load_dotenv

load_dotenv()

from langchain_core.prompts import ChatPromptTemplate, ChatMessagePromptTemplate
from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_openai import OpenAIEmbeddings,ChatOpenAI
from langchain_core.messages import HumanMessage, SystemMessage, AIMessage
from langchain_pinecone import PineconeVectorStore
from langchain_core.output_parsers import StrOutputParser, SimpleJsonOutputParser
from langchain_core.runnables import RunnablePassthrough
from operator import itemgetter



#Vector Embedding
llm = ChatGroq(model="llama-3.3-70b-versatile")
embeddings = HuggingFaceEmbeddings(model_name = "sentence-transformers/all-mpnet-base-v2")

#vector DB
vector_store = PineconeVectorStore(index_name= os.environ["INDEX_NAME"], embedding=embeddings)

retriver = vector_store.as_retriever(search_kwargs={"k":4})

prompt_template = ChatPromptTemplate.from_template(
    """Answer the following question based only on the follwoing context:
    {context}

    Question: {question}

    Provide the Answer: 
"""
)

def format_docs(docs):
    return "\n\n".join(doc.page_content for doc in docs)

def retrieval_chain_without_lcel(query:str):
    #1. Retrieve relavant docs
    docs = retriver.invoke(query)
    #2. format docs into contect string
    context = format_docs(docs)
    #3. Format prompt with context and question
    messages= prompt_template.format_messages(context=context,question=query)
    #4. invoke llm
    response = llm.invoke(messages)
    #5. Return Content
    return response.content

def create_retrievel_chain_with_lcel():

    retrievel_chain=(RunnablePassthrough.assign(
        context=itemgetter("question")| retriver | format_docs
    )
        | prompt_template 
        | llm 
        | StrOutputParser()
    )
    return retrievel_chain


if __name__ == "__main__":
    print("Implementation with LCEL without RAG")

    query = "how pinecone is useful in machine learning"

    result_without_lcel = retrieval_chain_without_lcel(query)
    print(result_without_lcel)

    chain_with_lcel = create_retrievel_chain_with_lcel()
    result_with_lcel = chain_with_lcel.invoke({"question":query})
    print(result_with_lcel)
