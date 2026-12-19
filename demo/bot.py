from pathlib import Path

import chromadb
import torch
from sentence_transformers import SentenceTransformer
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

DB_PATH = Path(__file__).parent.parent / "chroma_db"
COLLECTION_NAME = "harry_potter_bge_large_800_100"
EMBEDDING_MODEL = "BAAI/bge-large-en-v1.5"
LLM_NAME = "Qwen/Qwen3-4B"
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "
TOP_K = 10
MAX_NEW_TOKENS = 200
INSTRUCTIONS = (
    "You answer questions about the Harry Potter universe. "
    "Use only the wiki text you are given. "
    "If the answer is not in the text, say that you don't know. "
    "Answer in one to three sentences."
)
INSTRUCTIONS_ALONE = "You answer questions about the Harry Potter universe. Answer in one to three sentences."


class NerdBot:
    def __init__(self):
        self.collection = chromadb.PersistentClient(path=str(DB_PATH)).get_collection(COLLECTION_NAME)
        self.embedder = SentenceTransformer(
            EMBEDDING_MODEL, device="cuda", model_kwargs={"torch_dtype": torch.float16}
        )
        quantization = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16
        )
        self.tokenizer = AutoTokenizer.from_pretrained(LLM_NAME)
        self.llm = AutoModelForCausalLM.from_pretrained(
            LLM_NAME, quantization_config=quantization, device_map="cuda"
        )

    def answer(self, question):
        chunks = self.search(question)
        return self.generate(INSTRUCTIONS, self.build_prompt(question, chunks)), chunks

    def answer_alone(self, question):
        return self.generate(INSTRUCTIONS_ALONE, question)

    def search(self, question):
        query = self.embedder.encode([QUERY_PREFIX + question], normalize_embeddings=True)
        results = self.collection.query(query_embeddings=query.tolist(), n_results=TOP_K)
        return [
            {"title": meta["title"], "url": meta["url"], "score": 1 - dist, "text": doc}
            for doc, meta, dist in zip(results["documents"][0], results["metadatas"][0], results["distances"][0])
        ]

    def build_prompt(self, question, chunks):
        wiki_text = "\n\n".join(chunk["text"] for chunk in chunks)
        return f"Wiki text:\n\n{wiki_text}\n\nQuestion: {question}"

    def generate(self, instructions, prompt):
        messages = [{"role": "system", "content": instructions}, {"role": "user", "content": prompt}]
        text = self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
        inputs = self.tokenizer(text, return_tensors="pt").to("cuda")
        output = self.llm.generate(
            **inputs, max_new_tokens=MAX_NEW_TOKENS, do_sample=False, temperature=None, top_p=None, top_k=None
        )
        return self.tokenizer.decode(output[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip()
