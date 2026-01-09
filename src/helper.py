# from langchain.document_loaders import CSVLoader, DirectoryLoader
# from langchain.text_splitter import RecursiveCharacterTextSplitter
# from langchain.embeddings import HuggingFaceEmbeddings


# #Extract Data From the PDF File
# def load_csv_files(data):
#     loader = DirectoryLoader(data,
#                              glob="*.csv",
#                              loader_cls=CSVLoader)

#     documents = loader.load()
#     return documents



# #Split the Data into Text Chunks
# def text_split(extracted_data):
#     text_splitter=RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=20)
#     text_chunks=text_splitter.split_documents(extracted_data)
#     return text_chunks



# #Download the Embeddings from HuggingFace 
# def download_hugging_face_embeddings():
#     embeddings=HuggingFaceEmbeddings(model_name='sentence-transformers/all-MiniLM-L6-v2')  #this model return 384 dimensions
#     return embeddings


from langchain.document_loaders import CSVLoader, DirectoryLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.embeddings import HuggingFaceEmbeddings
from langchain_community.document_loaders import CSVLoader, DirectoryLoader
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain.schema import Document
import pandas as pd
import os

# Extract Data from CSV and Excel files
def load_csv_files(data):
    documents = []

    #  Load all .csv files in the data folder
    loader = DirectoryLoader(data, glob="*.csv", loader_cls=CSVLoader)
    documents += loader.load()

    #  Load the .xlsx file (FlyYara dataset)
    excel_path = os.path.join(data, "flyyara_full_dataset.xlsx")
    if os.path.exists(excel_path):
        df = pd.read_excel(excel_path)
        for _, row in df.iterrows():
            if pd.notna(row.get("response", "")):
                doc = Document(
                    page_content=row["response"],
                    metadata={"intent": row.get("intent", "unknown")}
                )
                documents.append(doc)

    return documents


#  Split the Data into Text Chunks
def text_split(extracted_data):
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=20)
    text_chunks = text_splitter.split_documents(extracted_data)
    return text_chunks


#  Download HuggingFace Embeddings
def download_hugging_face_embeddings():
    embeddings = HuggingFaceEmbeddings(model_name='sentence-transformers/all-MiniLM-L6-v2')
    return embeddings
