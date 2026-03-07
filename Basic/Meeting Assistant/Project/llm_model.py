import os

from dotenv import load_dotenv
from ibm_watsonx_ai.metanames import GenTextParamsMetaNames as GenParams
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_ibm import WatsonxLLM

load_dotenv(dotenv_path=r"D:\WrokSpace\GEN-AI\Multimodal-Generative-AI\.env")

parameters={
    GenParams.DECODING_METHOD: "sample",
    GenParams.MAX_NEW_TOKENS:512,
    GenParams.MIN_NEW_TOKENS:1,
    GenParams.TEMPERATURE:0.5,
    GenParams.TOP_K:50,
    GenParams.TOP_P:1
}

model_id = 'ibm/granite-4-h-small'
project_id=os.getenv("WATSONX_PROJECT_ID")
api_key=os.getenv("WATSONX_API_KEY")

llm=WatsonxLLM(
    model_id=model_id,
    url="https://eu-de.ml.cloud.ibm.com",
    project_id=project_id,
    api_key=api_key,
    params=parameters
)
# response=llm.invoke("what is cow ?")
# print(response)


template = """
Generate meeting minutes and a list of tasks based on the provided context.

Context:
{context}

Meeting Minutes:
- Key points discussed
- Decisions made

Task List:
- Actionable items with assignees and deadlines
"""

prompt=ChatPromptTemplate.from_template(template)

chain = (
    {"context": RunnablePassthrough()}  # Pass the transcript as context
    | prompt
    | llm
    | StrOutputParser()
)


