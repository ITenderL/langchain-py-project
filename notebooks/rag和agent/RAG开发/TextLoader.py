from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

text_loader = TextLoader(file_path="data/Python基础语法.txt", encoding="utf-8")
docs = text_loader.load()

splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000, # 切割长度
    chunk_overlap=50,  # 重叠长度
    separators=["\n\n", "\n", "(?<=\. )", " ", "", ".", "。"], # 切割的分隔符
    length_function=len # 统计字符的依据
)

split_docs = splitter.split_documents(docs)
print(f"加载了 {len(docs)} 个文档")
print(f"切分后，生成了 {len(split_docs)} 个片段")
for doc in split_docs:
    print("="*30)
    print(f"  [{doc.metadata.get('source', '?')}] {doc.page_content[:100]}...")
    print("="*30)
