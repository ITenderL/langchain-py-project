from langchain_community.document_loaders import JSONLoader

json_loader = JSONLoader(
    file_path="data/stu.json",
    jq_schema=".name",
    text_content=False,  # 抽取的是否为字符串，默认为True,
    json_lines=False
)
docs = json_loader.load()
print(docs)
