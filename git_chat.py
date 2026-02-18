from langchain_ollama import OllamaLLM
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_ollama import OllamaEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import PromptTemplate
import requests
import base64
import os

llm = OllamaLLM(model="phi3:mini", temperature=0.1)
GITHUB_TOKEN = os.getenv("GITHUB_TOKEN")

headers = {
    "Authorization": f"Bearer {GITHUB_TOKEN}",
    "Accept": "application/vnd.github+json",
}


new_repo = "https://api.github.com/repos/AbhiGurjar0/simpleecommerce/git/trees/main?recursive=1"
r = requests.get(new_repo, headers=headers).json()
print(r["tree"][0])

directories = []
valid_extensions = (".js", ".py", ".ts", ".md", ".json")
for item in r["tree"]:
    if (
        item["type"] == "blob"
        and item["path"].endswith(valid_extensions)
        and item["size"] < 200000
    ):
        blob_data = requests.get(item["url"]).json()
        print(blob_data)
        blob_content = blob_data["content"].replace("\n", "")
        decoded_content = base64.b64decode(blob_content).decode("utf-8")

        obj = {
            "filename": item["path"],
            "content": decoded_content,
            "type": item["type"],
        }
        directories.append(obj)


print(directories[1])

splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=150,
    separators=[
        "\nclass ",
        "\nfunction ",
        "\nconst ",
        "\nlet ",
        "\nvar ",
        "\nexport ",
        "\n\n",
        "\n",
        " ",
    ],
)
all_docs = []
for file in directories:
    docs = splitter.create_documents(
        texts=[file["content"]], metadatas=[{"filename": file["filename"]}]
    )
    all_docs.extend(docs)


embeddings = OllamaEmbeddings(model="nomic-embed-text")

vectorstores = FAISS.from_documents(all_docs, embeddings)
vectorstores.save_local("repo_idx")
vectorstore = FAISS.load_local("repo_idx", embeddings)


query = "HI what is the main goal of this repo"

retriever = vectorstores.as_retriever()

docs = retriever.get_relevant_documents(query)
context = "/n/n".join([doc.page_content for doc in docs])

prompt = PromptTemplate(
    template=""" This is the relevent docs : {docs} ,
      so from Above context you need to answer this:{query}
      """,
    input_variables=["docs", "query"],
)
final_prompt = prompt.invoke({"docs": context, "query": query})
res = llm.invoke(final_prompt)
print(res)
