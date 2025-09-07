import os
from dotenv import load_dotenv

from llama_index.core import VectorStoreIndex
from llama_index.readers.web import SimpleWebPageReader
from llama_index.llms.openai import OpenAI

# Load environment variables
load_dotenv()


def main(url: str) -> None:
    # Load webpage
    documents = SimpleWebPageReader(html_to_text=True).load_data(urls=[url])
    # Build index
    index = VectorStoreIndex.from_documents(documents)
    print('index', index)
    
    # Create query engine with LLM
    query_engine = index.as_query_engine()
    
    # Run query
    response = query_engine.query("What is GenAI?")
    print("Response:", response)


if __name__ == "__main__":
    main("https://medium.com/@raja.gupta20/generative-ai-for-beginners-part-1-introduction-to-ai-eadb5a71f07d")
