import os
import re
import tempfile
import warnings

import nltk
import pandas as pd
import PyPDF2
from dotenv import load_dotenv
from flask import Flask, request, render_template
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

from langchain_openai import ChatOpenAI
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import CharacterTextSplitter
from langchain.prompts import PromptTemplate
from langchain.chains import LLMChain
from langchain.output_parsers import StructuredOutputParser, ResponseSchema
from langgraph.graph import StateGraph

warnings.filterwarnings("ignore")

load_dotenv()
openai_api_key = os.getenv("OPENAI_API_KEY")

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 25 * 1024 * 1024  # 25 MB

nltk.download("punkt", quiet=True)

schemas = [
    ResponseSchema(name="Name", description="Full name of the candidate"),
    ResponseSchema(name="Email", description="Valid email address"),
    ResponseSchema(name="Phone", description="Phone number as string"),
    ResponseSchema(name="Skills", description="List of skills, comma separated"),
    ResponseSchema(name="Education", description="List of education qualifications, comma separated"),
]
parser = StructuredOutputParser.from_response_schemas(schemas)
format_instructions = parser.get_format_instructions()

llm = ChatOpenAI(
    model="gpt-3.5-turbo",
    temperature=0,
    openai_api_key=openai_api_key,
)

prompt_extract = """
Extract the following details from the resume text below.

{format_instructions}

Resume Text:
{text}
"""

r_prompt = PromptTemplate.from_template(prompt_extract)
r_chain = LLMChain(llm=llm, prompt=r_prompt)

model = SentenceTransformer("all-MiniLM-L6-v2")


class Resume(dict):
    pdf_path: str
    documents: list
    split_docs: list
    result: list
    df: pd.DataFrame


def load_pdf(pdf_path: str):
    loader = PyPDFLoader(pdf_path)
    return loader.load()


def split_text(documents: list):
    splitter = CharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    return splitter.split_documents(documents)


def extract_info(docs: list):
    result = []
    for document in docs:
        text = document.page_content
        response = r_chain.run(text=text, format_instructions=format_instructions)
        parsed = parser.parse(response)
        result.append(
            {
                "Name": parsed.get("Name", ""),
                "Email": parsed.get("Email", ""),
                "Phone": parsed.get("Phone", ""),
                "Skills": parsed.get("Skills", ""),
                "Education": parsed.get("Education", ""),
            }
        )
    return result


def load_resume(state):
    pdf_path = state.get("pdf_path")
    documents = load_pdf(pdf_path)
    return {**state, "documents": documents}


def split_info(state):
    split_docs = split_text(state["documents"])
    state["split_docs"] = split_docs
    return state


def extract_details(state):
    extracted = extract_info(state["split_docs"])
    state["result"] = extracted
    return state


def data_frame(state):
    df = pd.DataFrame(state["result"])
    state["df"] = df
    return state


builder = StateGraph(Resume)
builder.add_node("load_resume", load_resume)
builder.add_node("split_info", split_info)
builder.add_node("extract_details", extract_details)
builder.add_node("data_frame", data_frame)
builder.set_entry_point("load_resume")
builder.add_edge("load_resume", "split_info")
builder.add_edge("split_info", "extract_details")
builder.add_edge("extract_details", "data_frame")
builder.set_finish_point("data_frame")
graph = builder.compile()


def clean_text(text: str) -> str:
    text = text.lower()
    text = re.sub(r"[^a-z\s]", " ", text)
    text = re.sub(r"\s+", " ", text)
    words = text.split()
    words = [word for word in words if word not in ENGLISH_STOP_WORDS and len(word) > 2]
    return " ".join(list(set(words)))


def read_pdf_text(file_storage) -> str:
    file_storage.stream.seek(0)
    reader = PyPDF2.PdfReader(file_storage)
    text = ""
    for page in reader.pages:
        page_text = page.extract_text()
        if page_text:
            text += page_text
    file_storage.stream.seek(0)
    return text


def process_resume_file(file_storage):
    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
        file_storage.save(tmp.name)
        temp_path = tmp.name

    try:
        output = graph.invoke({"pdf_path": temp_path})
        if "df" in output:
            df = output["df"]
            df["File"] = file_storage.filename
            return df
        return pd.DataFrame()
    finally:
        if os.path.exists(temp_path):
            os.remove(temp_path)


@app.route("/", methods=["GET", "POST"])
def index():
    extracted_table = None
    score_table = None
    message = None
    message_type = "success"

    if request.method == "POST":
        uploaded_files = request.files.getlist("resumes")
        jd_file = request.files.get("jd_file")

        if not uploaded_files or uploaded_files[0].filename == "":
            message = "Please upload at least one resume PDF."
            message_type = "error"
            return render_template(
                "index.html",
                extracted_table=extracted_table,
                score_table=score_table,
                message=message,
                message_type=message_type,
            )

        if not jd_file or jd_file.filename == "":
            message = "Please upload a job description PDF."
            message_type = "error"
            return render_template(
                "index.html",
                extracted_table=extracted_table,
                score_table=score_table,
                message=message,
                message_type=message_type,
            )

        try:
            all_results = []
            for uploaded_file in uploaded_files:
                df = process_resume_file(uploaded_file)
                if not df.empty:
                    all_results.append(df)

            if all_results:
                final_df = pd.concat(all_results, ignore_index=True)
                extracted_table = final_df.to_html(classes="table", index=False, escape=False)
            else:
                message = "Failed to extract data from resumes."
                message_type = "error"

            jd_text = read_pdf_text(jd_file)
            jd_combined = clean_text(jd_text)
            jd_embedding = model.encode([jd_combined])

            results = []
            for file in uploaded_files:
                resume_text = read_pdf_text(file)
                resume_combined = clean_text(resume_text)
                resume_embedding = model.encode([resume_combined])
                similarity = cosine_similarity(jd_embedding, resume_embedding)[0][0] * 100
                results.append(
                    {
                        "Resume Name": file.filename,
                        "Skill Match Score (%)": round(similarity, 2),
                    }
                )

            score_df = pd.DataFrame(results).sort_values(
                by="Skill Match Score (%)", ascending=False
            )
            score_table = score_df.to_html(classes="table", index=False, escape=False)

            if not message:
                message = "All resumes processed successfully."
                message_type = "success"

        except Exception as exc:
            message = f"Error: {str(exc)}"
            message_type = "error"

    return render_template(
        "index.html",
        extracted_table=extracted_table,
        score_table=score_table,
        message=message,
        message_type=message_type,
    )


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port, debug=True)
