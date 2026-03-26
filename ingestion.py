import os

from dotenv import load_dotenv
load_dotenv()

from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import CharacterTextSplitter
from langchain_groq import ChatGroq
from langchain_openai import OpenAIEmbeddings
from langchain_pinecone import PineconeVectorStore
from langchain_huggingface import HuggingFaceEmbeddings



if __name__ == '__main__':
    print(">>>Ingesting>>>")
    #load

    loader = TextLoader("/Users/phanidharreddy/Desktop/langchain/RAG/mediumblog1.txt", encoding='UTF-8')
    document= loader.load()

    print(">>split>>")
    text_splitter = CharacterTextSplitter(chunk_size=800, chunk_overlap=0)
    texts= text_splitter.split_documents(document)
    print(f"created {len(texts)} chunks")

    llm = ChatGroq(model="llama-3.3-70b-versatile")
    print(">>embedding>>")

    embeddings = HuggingFaceEmbeddings(
        model_name = "sentence-transformers/all-mpnet-base-v2"
    )
    print("Vector-DB store")

    PineconeVectorStore.from_documents(texts,embeddings, index_name=os.environ['INDEX_NAME'])
    print("finshed>>>>")

