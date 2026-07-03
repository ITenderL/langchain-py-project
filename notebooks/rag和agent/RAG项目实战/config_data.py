md5_path="./md5.txt"

# chroma
collection_name="rag"
persist_directory="./data/chroma_db"

# splitter
chunk_size=1000
chunk_overlap=100
separators=["\n\n", "\n", " ", "", ".", "。"]
max_spliter_char_number=1000