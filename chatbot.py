from langchain.document_loaders import PyPDFLoader
from langchain.text_splitter import CharacterTextSplitter
from langchain.embeddings import OpenAIEmbeddings
from langchain.vectorstores import FAISS
from langchain.chains import RetrievalQA
from langchain.chat_models import ChatOpenAI

# Carregar PDF
loader = PyPDFLoader("data/artigos.pdf")
documents = loader.load()

# Dividir texto
text_splitter = CharacterTextSplitter(chunk_size=1000, chunk_overlap=100)
texts = text_splitter.split_documents(documents)

# Criar embeddings
embeddings = OpenAIEmbeddings()

# Criar banco vetorial
db = FAISS.from_documents(texts, embeddings)

# Criar sistema de busca
retriever = db.as_retriever()

# Criar chatbot
qa = RetrievalQA.from_chain_type(
    llm=ChatOpenAI(),
    retriever=retriever
)

print("Chatbot pronto! Digite sua pergunta:")

while True:
    pergunta = input("Você: ")
    resposta = qa.run(pergunta)
    print("Bot:", resposta)