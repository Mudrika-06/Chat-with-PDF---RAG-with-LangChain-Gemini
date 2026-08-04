import os
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough
import streamlit as st
import numpy
import time
from PIL import Image
from dotnev import load_dotnev


#==========step 2 API KEYs=======
st.set_page_config(page_title = "Chat with pdf",
                   layout = "wide")
st.sidebar.title("Set api config")
st.title("RAG based chat with pdf", type = "password")
GOOGLE_API_KEY = st.sidebar.text_input("GOOGLE_API_KEY", type = "password")
os.environ["GOOGLE_API_KEY"] = GOOGLE_API_KEY

if GOOGLE_API_KEY:
  st.sidebar.success("API key loaded!")
else:
  st.sidebar.info("Give API KEY")

#=======step 3 LOAD PDF============
uploaded_file = st.sidebar.file_uploaded("Uploaded pdf file", type = ["pdf"])
if uploaded_file:
  with st.spinner("READING PDF FILE"):
    data = uploaded_file.read()
    st.sidebar.pdf(data)

if uploaded_file is not None: 
  save_dir = "pdf_files"
  if not os.path.exists(save_dir):
    os.makedirs(save_dir)

file_path = os.path.join(save_dir, uploaded_file.name)
with open(file_path, "wb") as f:
  f.write(uploaded_file.getbuffer())
  st.write(file_path)

#============step 4: load resources=========

@st.cache_data
def load_documents():
  loader = PyPDFLoader(file_path)
  documents = loader.load()
  return documents
  # st.cache data: to load data only one time
  # st.cache_resource: to load resource only one time

@st.cache resource
def load_embedding():
  embeddings = HuggingFaceEmbeddings (model_name="all-MiniLM-L6-v2")
  return embeddings

@st.cache_data
def get_splitted_chunks():
  splitter = RecursiveCharacterTextSplitter( chunk_size=1000,
                                            chunk_overlap=200)
  chunks = splitter.split_documents (documents)
  return chunks

#=====================STEP 5: GET and LOAD DOCS=========
documents = load_documents ()
embeddings = load_embedding()
chunks = get_splitted_chunks()
@st.cache_data
def create_vector_db(chunks, _embeddings): # To Build Vector DB
  vectorstore = FAISS.from_documents (chunks, _embeddings) 
  vectorstore.save_local("faiss_index")
  return vectorstore

@st.cache_data
def create_retriever( _vectorstore, k_value): 
  retriever =  _vectorstore.as_retriever(search_kwargs={"k": k_value})
  return retriever

vectorstore = create_vector_db(chunks, embeddings) 
k_slider = st.sidebar.slider("Select top-K Value",min_value = 1, max_value = 10)
retriever = create_retriever(vectorstore, k_slider )


#==================step 6=============
llm = ChatGoogleGenerativeAI (model="gemini-3.5-flash")
prompt = ChatPromptTemplate.from_template("""
Answer the question using ONLY the context below.
If the answer isn't in the context, say "I don't know based on the document."
Context: {context}
Question: {question}
""")
def format_docs(docs): # Join chunks of retrieved docs 
  return "\n\n".join(doc.page_content for doc in docs)

with st.spinner("Building RAG Chain"):
  rag_chain = ( {"context": retriever | format_docs, "question": RunnablePassthrough()}
               | prompt
               |llm
               | StrOutputParser())

# ==================GET USER INPUT==========
user_question = st.text_area("Ask Question: ")
if user question:
  if st.button("Get Answer"):
    with st.spinner("Wait..."):
      st.write_stream(rag_chain.stream(user_question))
    answer = rag_chain.invoke(user_question) 
    st.markdown(answer)




