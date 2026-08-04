# ============= STEP 1: LOAD MODULES =============
import os
import streamlit as st

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

from langchain_google_genai import ChatGoogleGenerativeAI

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough


# ============= STEP 2: PAGE CONFIG =============
st.set_page_config(page_title="Chat-With-PDF", layout="wide")

st.sidebar.title("SET API CONFIG")
st.title("📚 RAG Based Chat With PDF")

GOOGLE_API_KEY = st.sidebar.text_input(
    "GOOGLE_API_KEY",
    type="password"
)

if GOOGLE_API_KEY:
    os.environ["GOOGLE_API_KEY"] = GOOGLE_API_KEY
    st.sidebar.success("API Key Loaded!")
else:
    st.sidebar.info("Please enter your Google API Key.")
    st.stop()


# ============= STEP 3: UPLOAD PDF =============
uploaded_file = st.sidebar.file_uploader(
    "Upload PDF",
    type=["pdf"]
)

if uploaded_file is None:
    st.info("Please upload a PDF file.")
    st.stop()

save_dir = "pdf_files"
os.makedirs(save_dir, exist_ok=True)

file_path = os.path.join(save_dir, uploaded_file.name)

with open(file_path, "wb") as f:
    f.write(uploaded_file.getbuffer())

st.sidebar.success("PDF Uploaded Successfully!")
st.sidebar.write(uploaded_file.name)


# ============= STEP 4: LOAD RESOURCES =============
@st.cache_resource
def load_documents(path):
    loader = PyPDFLoader(path)
    return loader.load()


@st.cache_resource
def load_embeddings():
    return HuggingFaceEmbeddings(
        model_name="all-MiniLM-L6-v2"
    )


@st.cache_resource
def split_documents(documents):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200
    )
    return splitter.split_documents(documents)


documents = load_documents(file_path)
embeddings = load_embeddings()
chunks = split_documents(documents)


# ============= STEP 5: VECTOR DATABASE =============
@st.cache_resource
def create_vector_db(chunks, embeddings):
    vectorstore = FAISS.from_documents(chunks, embeddings)
    vectorstore.save_local("faiss_index")
    return vectorstore


@st.cache_resource
def create_retriever(vectorstore, k):
    return vectorstore.as_retriever(
        search_kwargs={"k": k}
    )


vectorstore = create_vector_db(chunks, embeddings)

k_slider = st.sidebar.slider(
    "Top K Chunks",
    min_value=1,
    max_value=10,
    value=4
)

retriever = create_retriever(vectorstore, k_slider)


# ============= STEP 6: CREATE RAG CHAIN =============
llm = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",
    google_api_key=GOOGLE_API_KEY,
    temperature=0
)

prompt = ChatPromptTemplate.from_template("""
Answer the question using ONLY the context below.

If the answer is not available in the context,
simply reply:

"I don't know based on the document."

Context:
{context}

Question:
{question}
""")


def format_docs(docs):
    return "\n\n".join(doc.page_content for doc in docs)


rag_chain = (
    {
        "context": retriever | format_docs,
        "question": RunnablePassthrough()
    }
    | prompt
    | llm
    | StrOutputParser()
)


# ============= STEP 7: CHAT =============
st.subheader("Ask Questions from your PDF")

user_question = st.text_area("Enter your question")

if st.button("Get Answer") and user_question:

    with st.spinner("Generating Answer..."):

        try:
            st.write_stream(
                rag_chain.stream(user_question)
            )

        except Exception as e:
            st.error(f"Error: {e}")
