from langchain_community.document_loaders import WebBaseLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from chromadb import Client
from chromadb.utils import embedding_functions
import chromadb

def test_ingestion():
    
    client = Client()

    # Create or get a collection
    client = chromadb.PersistentClient(path="./chroma_db")
    collection = client.get_or_create_collection(
        name="tax_education",
        embedding_function=embedding_functions.DefaultEmbeddingFunction()
    )

    urls = [
        "https://www.investopedia.com/terms/i/incometax.asp",

        "https://www.investopedia.com/terms/e/excisetax.asp",

        "https://www.investopedia.com/articles/personal-finance/112415/5-states-without-sales-tax.asp",

        "https://www.investopedia.com/terms/i/iso.asp",

        "https://www.investopedia.com/terms/a/alternativeminimumtax.asp",

        "https://www.investopedia.com/articles/active-trading/061615/how-stock-options-are-taxed-reported.asp",

        "https://www.investopedia.com/ask/answers/06/capitalgainhomesale.asp",

        "https://www.investopedia.com/articles/investing/060313/what-determines-your-cost-basis.asp",

        "https://www.investopedia.com/articles/personal-finance/060315/tax-documents-you-should-always-keep.asp",

        "https://www.investopedia.com/terms/c/capitalimprovement.asp",

        "https://www.investopedia.com/terms/c/closingcosts.asp",

        "https://www.investopedia.com/articles/pf/06/homesaletax.asp",

        "https://www.investopedia.com/articles/pf/07/amtbasics.asp",

        "https://www.investopedia.com/terms/s/standarddeduction.asp",

        "https://www.investopedia.com/common-tax-mistakes-to-avoid-8779668",

        "https://www.investopedia.com/how-to-file-taxes-for-your-side-hustle-11838587",

        "https://www.investopedia.com/virginia-new-york-colorado-alaska-new-jersey-georgia-residents-get-checks-11821495",

        "https://www.investopedia.com/percentage-of-americans-donating-to-charity-11792300",

        "https://www.investopedia.com/taxpayers-and-the-big-beautiful-bill-11766782",

        "https://www.investopedia.com/trumps-tax-bill-makes-a-big-change-that-could-impact-high-earners-especially-those-in-new-york-and-california-11779390",

        "https://www.investopedia.com/this-simple-tax-tactic-could-help-you-offset-stock-losses-11730261"
    ]

    docs = [WebBaseLoader(url).load() for url in urls]

    docs_list = [item for sublist in docs for item in sublist]

    text_splitter = RecursiveCharacterTextSplitter.from_tiktoken_encoder(
        chunk_size=100, chunk_overlap=50
    )
    doc_splits = text_splitter.split_documents(docs_list)

    texts = [doc.page_content for doc in doc_splits]
    metadatas = [doc.metadata for doc in doc_splits]
    ids = [f"doc_{i}" for i in range(len(doc_splits))]

    # Add to ChromaDB
    collection.add(
        documents=texts,
        metadatas=metadatas,
        ids=ids
    )
    print(f"Added {len(doc_splits)} document chunks to ChromaDB")

