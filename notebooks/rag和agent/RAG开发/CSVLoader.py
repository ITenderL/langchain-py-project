from langchain_community.document_loaders import CSVLoader

csv_loader = CSVLoader(
    file_path="data/stu.csv",
    encoding="utf-8"
)

docs = csv_loader.load()
print(docs)


csv_loader = CSVLoader(
    file_path="data/stu.csv",
    encoding="utf-8",
    source_column="name",
)
docs = csv_loader.load()
print(f"加载了 {len(docs)} 行数据")
for doc in docs:
    print(f"  [{doc.metadata.get('source', '?')}] {doc.page_content[:100]}")

