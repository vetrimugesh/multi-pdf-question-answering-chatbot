from pypdf import PdfWriter
import fitz
from langchain_text_splitters import RecursiveCharacterTextSplitter
from transformers import pipeline
from sentence_transformers import SentenceTransformer
import faiss
import numpy as np
from langchain_huggingface import HuggingFacePipeline

def merge_pdfs(file_list, output_filename):
    # Create an instance of PdfWriter
    writer = PdfWriter()

    for pdf in file_list:
        try:
            writer.append(pdf)
            print(f"Successfully added: {pdf}")
        except Exception as e:
            print(f"Skipping corrupted file '{pdf}': {e}")

    with open(output_filename, "wb") as output_file:
        writer.write(output_file)
    
    writer.close()
    print(f"\nMerged PDF saved as: {output_filename}")

files_to_merge = ["15.pdf", "70626.pdf", "Sample+Health+Related+Fitness+4 copy.pdf"]
merge_pdfs(files_to_merge, "result.pdf")

doc = fitz.open("result.pdf")

full_text = ""
for page in doc:
    full_text += page.get_text()

doc.close()

print("Text length:", len(full_text))


text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=700,
    chunk_overlap=100
)

texts = text_splitter.split_text(full_text)

print("Chunks:", len(texts))

print()

model = SentenceTransformer('intfloat/multilingual-e5-large')
doc_embeddings = model.encode(
    ["passage: " + t for t in texts],
    batch_size=32,
    normalize_embeddings=True
)

doc_embeddings = np.array(doc_embeddings).astype("float32")

dimensions = doc_embeddings.shape[1]
print(dimensions)
index = faiss.IndexFlatIP(dimensions)   
index.add(doc_embeddings)

print("Total vectors:", index.ntotal)

query = input("")

query_embedding = model.encode(
    ["query: " + query],   
    normalize_embeddings=True
).astype("float32")       

k = 5
D, I = index.search(query_embedding, k)  
print(D,I)
retrieved_chunks = []
for score, idx in zip(D[0], I[0]):
    retrieved_chunks.append(texts[idx])

retriever = "\n\n".join(retrieved_chunks)

def get_llm():
    hf_pipeline = pipeline(
        task="text-generation",
        model="Qwen/Qwen2.5-1.5B-Instruct",
        tokenizer="Qwen/Qwen2.5-1.5B-Instruct",
        max_new_tokens=256,
        temperature=0.1,
        device=-1,   
    )
    return HuggingFacePipeline(pipeline=hf_pipeline)

question = query

prompt = f"""
You are a strict question-answering system.

RULES:
- Answer ONLY from the given context
- Do NOT use prior knowledge
- If answer is missing → say: I don't know
- Answer in bullet points only

CONTEXT:
{context}

QUESTION:
{query}

ANSWER:
"""

llm = get_llm()
response = llm.invoke(prompt)
print(response)