import os
from dotenv import load_dotenv

from llama_index.core import VectorStoreIndex
from llama_index.readers.web import SimpleWebPageReader
from llama_index.llms.openai import OpenAI

# Load environment variables
load_dotenv()


def main(url: str) -> None:
    # Load webpage
    documents = SimpleWebPageReader(url).load_data()
    # Build index
    index = VectorStoreIndex.from_documents(documents)
    
    # Create query engine with LLM
    query_engine = index.as_query_engine()
    
    # Run query
    response = query_engine.query("Query You want to Ask from the System ")
    print("Response:", response)


if __name__ == "__main__":
    main("local-txt-path-from-the-system")
