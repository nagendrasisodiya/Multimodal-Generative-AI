import os
from http.client import responses

from dotenv import load_dotenv
from ibm_watsonx_ai import Credentials
from ibm_watsonx_ai.foundation_models import ModelInference
from ibm_watsonx_ai.foundation_models.schema import TextChatParameters


load_dotenv(dotenv_path=r"D:\WrokSpace\GEN-AI\Multimodal-Generative-AI\.env")

# This function removes all characters outside the ASCII range from a given text.
# ASCII characters include standard English letters, numbers, and symbols.
# It ensures compatibility with systems or models that only process ASCII characters and helps avoid errors caused by unsupported symbols such as emojis or accented letter
def remove_non_ascii(text):
    return ''.join(i for i in text if ord(i) <128)


# Product assistant function
# The product_assistant function processes transcripts of the sample earnings call to ensure that financial product terms are correctly formatted.
# It uses a detailed system prompt to transform terms (e.g., '401k' to '401(k) retirement savings plan') and resolves contextual ambiguities for acronyms such as 'LTV'.
# Note that in this project, this assistant is specifically designed to work with financial terminology.
#
# It concatenates the user input with the prompt and sends it to a language model (meta-llama/llama-3-2-11b-vision-instruct) using the ModelInference class.
# Llama 3.2 collection represents a new generation of multimodal models that build upon the foundation established by Llama 3.1.
# Parameters such as temperature (randomness) and top_p (output diversity) customize the model's response.
# The function returns the formatted transcript after the model processes the input.

def product_assistant(ascii_transcript):
    system_prompt = """You are an intelligent assistant specializing in financial products;
        your task is to process transcripts of earnings calls, ensuring that all references to
         financial products and common financial terms are in the correct format. For each
         financial product or common term that is typically abbreviated as an acronym, the full term 
        should be spelled out followed by the acronym in parentheses. For example, '401k' should be
         transformed to '401(k) retirement savings plan', 'HSA' should be transformed to 'Health Savings Account (HSA)' ,
         'ROA' should be transformed to 'Return on Assets (ROA)', 'VaR' should be transformed to 'Value at Risk (VaR)',
         and 'PB' should be transformed to 'Price to Book (PB) ratio'. Similarly, transform spoken numbers representing financial products into their numeric representations,
         followed by the full name of the product in parentheses. For instance, 'five two nine' to '529 (Education Savings Plan)' and 'four zero one k' to '401(k) (Retirement Savings Plan)'.
         However, be aware that some acronyms can have different meanings based on the context (e.g., 'LTV' can stand for 'Loan to Value' or 'Lifetime Value').
         You will need to discern from the context which term is being referred to  and apply the appropriate transformation.
         In cases where numerical figures or metrics are spelled out but do not represent specific financial products (like 'twenty three percent'), these should be left as is.
         Your role is to analyze and adjust financial product terminology in the text. Once you've done that, produce the adjusted transcript and a list of the words you've changed"""


    prompt_input=system_prompt+"\n"+ascii_transcript

    message=[
        {
            "role":"user",
            "content":prompt_input
        }
    ]

    model_id=f"meta-llama/llama-3-2-11b-vision-instruct"

    params=TextChatParameters(
        temperature=0.2,
        top_p=0.6
    )
    credential = Credentials(
        url='https://eu-de.ml.cloud.ibm.com',
        api_key=os.getenv("WATSONX_API_KEY")
    )
    project_id=os.getenv("WATSONX_PROJECT_ID")
    llm_model=ModelInference(
        model_id=model_id,
        credentials=credential,
        project_id=project_id,
        params=params
    )

    response=llm_model.chat(messages=message)

    return response['choices'][0]['message']['content']