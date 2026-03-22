import base64
import os

import requests
from dotenv import load_dotenv
from ibm_watsonx_ai import Credentials, APIClient
from ibm_watsonx_ai.foundation_models import ModelInference
from ibm_watsonx_ai.foundation_models.schema import TextChatParameters

load_dotenv(dotenv_path=r'D:\WrokSpace\GEN-AI\Multimodal-Generative-AI\.env')

credentials=Credentials(
    url="https://eu-de.ml.cloud.ibm.com",
    api_key=os.getenv("WATSONX_API_KEY")
)
# client=APIClient(credentials=credentials)
# print(client.foundation_models.TextModels.show())

project_id=os.getenv("WATSONX_PROJECT_ID")
model_id="meta-llama/llama-3-2-90b-vision-instruct"
params=TextChatParameters()

model=ModelInference(
    model_id=model_id,
    credentials=credentials,
    project_id=project_id,
    params=params
)


# image processing
# processing local img
def prepare_img(img_path):
    with open(img_path, "rb") as img_file:
        encoded_img=base64.b64encode(img_file.read()).decode("utf-8")
    return encoded_img
# processing img through url
def prepare_img_from_url(img_url):
    response=requests.get(img_url)
    encoded_img=base64.b64encode(response.content).decode("utf-8")
    return encoded_img

def query_model(encoded_img, user_query, system_prompt="""" you are an expert assistant who helps analyzing images.
                                                        please provide detailed observation and answer user question based on what you see in image"""):
    messages=[
        {
            "role":"user",
            "content":[
                {
                    "type":"text",
                    "text":system_prompt+user_query
                },{
                    "type":"image_url",
                    "image_url":{
                        "url":"data:image/jpeg;base64,"+encoded_img
                    }
                }
            ]
        }
    ]
    response=model.chat(messages=messages)
    return response['choices'][0]['message']['content']

encoded_img1=prepare_img("img_1.png")
query="what actually you seeing in image, also tell me if there is anything unusual"

response=query_model(encoded_img=encoded_img1,
                     user_query=query)
print("Model response for img1 and query-1", response)
