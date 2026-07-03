from langchain_chroma import Chroma
from langchain_community.embeddings import DashScopeEmbeddings
from langchain_community.document_loaders import CSVLoader
import os
from dotenv import load_dotenv

load_dotenv()

vector_store = Chroma(
    collection_name="test",  # 集合名称
    embedding_function=DashScopeEmbeddings(
        model="text-embedding-v3",
        dashscope_api_key=os.getenv("DASHSCOPE_API_KEY")
    ),
    persist_directory="./data/chroma_db"
)

# loader = CSVLoader(
#     file_path="./data/info.csv",
#     encoding="utf-8",
#     source_column="source"
# )
#
# docs = loader.load()
#
# print(docs[1])

# 向量存储
# 1.新增
# vector_store.add_documents(
#     documents=docs,
#     ids=["id" + str(i) for i in range(1, len(docs) + 1)]
# )

# 2.删除
# vector_store.delete(["id1", "id2"])

# 3.查询
result = vector_store.similarity_search(
    query="python是不是简单易学呀",
    k=3,
    filter={"source": "传智教育"}
)
print(result)
