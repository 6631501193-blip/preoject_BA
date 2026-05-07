import streamlit as st
import os
from langchain_huggingface import HuggingFaceEmbeddings, HuggingFaceEndpoint
from langchain_community.vectorstores import FAISS
from langchain.prompts import PromptTemplate
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain.chains import create_retrieval_chain

# --- 1. CONFIGURATION ---
# แนะนำให้ใช้ st.secrets เพื่อความปลอดภัยของ API Token
# โดยไปที่ Streamlit Cloud Dashboard > Settings > Secrets แล้วใส่:
# HF_TOKEN = "your_huggingface_token_here"
HF_TOKEN = st.secrets.get("HF_TOKEN") or "ใส่_API_Token_ของคุณตรงนี้ถ้าไม่ได้ใช้_Secrets"

@st.cache_resource
def load_rag_system():
    # 1.1 Load Embeddings (รันบน CPU ของ Streamlit Cloud ได้เพราะโมเดลเล็ก)
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2",
        model_kwargs={'device': 'cpu'}
    )

    # 1.2 Load Vector Store จากโฟลเดอร์ faiss_index
    if os.path.exists("faiss_index"):
        vectorstore = FAISS.load_local(
            "faiss_index",
            embeddings,
            allow_dangerous_deserialization=True
        )
    else:
        st.error("❌ ไม่พบโฟลเดอร์ faiss_index กรุณาอัปโหลดโฟลเดอร์นี้ขึ้น GitHub พร้อมกับ app.py")
        st.stop()

    retriever = vectorstore.as_retriever(search_kwargs={"k": 3})

    # 1.3 Load LLM ผ่าน Inference API (ไม่ต้องโหลดโมเดลลง RAM)
    # หมายเหตุ: openthaigpt อาจไม่เปิดให้ใช้ฟรีผ่าน API ตลอดเวลา
    # หากรันไม่ได้ แนะนำเปลี่ยน repo_id เป็น "scb10x/llama-3-typhoon-v1.5-8b-instruct"
    model_id = "openthaigpt/openthaigpt-1.0.0-7b-chat"

    llm = HuggingFaceEndpoint(
        repo_id=model_id,
        huggingfacehub_api_token=HF_TOKEN,
        max_new_tokens=512,
        temperature=0.3,
        top_p=0.9,
        repetition_penalty=1.15,
        # ต้องใส่ task เพื่อให้ส่งข้อมูลถูกประเภท
        task="text-generation"
    )

    # 1.4 Setup Prompt & Chain
    template = """
    You are the "MFU TOEIC Smart Assistant," a helpful and polite AI peer.
    Your goal is to answer questions about TOEIC registration at Mae Fah Luang University
    using ONLY the provided context. If the answer isn't in the context, say you don't know.

    Context: {context}
    Question: {input}

    Answer in Thai (or English if the user asks in English):
    """
    prompt_template = PromptTemplate(template=template, input_variables=["context", "input"])

    # สร้าง Retrieval Chain
    combine_docs_chain = create_stuff_documents_chain(llm, prompt_template)
    return create_retrieval_chain(retriever, combine_docs_chain)

# --- 2. STREAMLIT UI ---
st.set_page_config(page_title="MFU TOEIC Smart Assistant", layout="centered")

st.title("🤖 MFU TOEIC Smart Assistant")
st.subheader("BDA_Project2_Group5")

# เรียกใช้งาน RAG System
try:
    rag_chain = load_rag_system()
except Exception as e:
    st.error(f"Error loading system: {e}")
    st.stop()

with st.expander("View Group Members"):
    st.write("""
    **Member group 5:**
    - 6631501023 - Jiranya Arun
    - 6631501026 - Chanisara Pathrugsa
    - 6631501067 - Nurulhuda Adam Ishaq
    - 6631501081 - Phloiphailin Khampuk
    - 6631501131 - Chaw Chaw Latt
    - 6631501193 - Yoon Thedar Cho
    """)

st.markdown("---")

# --- 3. CHAT HISTORY ---
if "messages" not in st.session_state:
    st.session_state.messages = []

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# --- 4. CHAT LOGIC ---
if prompt := st.chat_input("Ask me about MFU TOEIC..."):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("MFU Smart Assistant is thinking..."):
            try:
                response = rag_chain.invoke({"input": prompt})
                answer = response["answer"]

                # ตัดคำตอบส่วนที่อาจจะมี Prompt หลุดออกมา (ถ้ามี)
                if "Answer in Thai" in answer:
                    answer = answer.split("Answer in Thai")[-1].strip()

                st.markdown(answer)
                st.session_state.messages.append({"role": "assistant", "content": answer})

            except Exception as e:
                st.error(f"An error occurred: {e}")
                st.info("Tip: Check if your HF_TOKEN is valid or if the Model is currently available on HF API.")
