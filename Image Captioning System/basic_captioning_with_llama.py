import base64
import os

import requests
from dotenv import load_dotenv
from ibm_watsonx_ai import Credentials, APIClient
from ibm_watsonx_ai.foundation_models import ModelInference
from ibm_watsonx_ai.foundation_models.schema import TextChatParameters

load_dotenv(dotenv_path=r'D:\WrokSpace\GEN-AI\Multimodal-Generative-AI\.env')

credential=Credentials(
    url="https://eu-de.ml.cloud.ibm.com",
    api_key=os.getenv("WATSONX_API_KEY")
)

client=APIClient(credential)
# print(client.foundation_models.TextModels.show())


model_id='meta-llama/llama-4-maverick-17b-128e-instruct-fp8'
project_id=os.getenv("WATSONX_PROJECT_ID")
params=TextChatParameters()
# print(params)


model=ModelInference(
    model_id=model_id,
    credentials=credential,
    project_id=project_id,
    params=params
)



def generate_model_response(encoded_img, query, assist_prompt="you are a helpful assistant. "
                                                              "Answer the following user query in 1 or 2 sentences"):
    message=[
        {
            "role":"user",
            "content":[
                {
                    "type":"text",
                    "text":assist_prompt+query
                },
                {
                    "type":"image_url",
                    "image_url":{
                        "url": f"data:image/jpeg;base64,{encoded_img}"
                            #     "data:"  # → "hey this is inline data, not a web link"
                            #     "image/jpeg"  # → "specifically it's a JPEG image"
                            #     ";base64,"  # → "and it's encoded in base64 format"
                            #      {encoded_img}  # → your actual base64 image data
                    }
                }
            ]
        }
    ]
    response=model.chat(messages=message)
    print(response)
    return response['choices'][0]['message']['content']



image_urls = [
    'https://images.pexels.com/photos/462118/pexels-photo-462118.jpeg',
    'https://images.pexels.com/photos/35011/people-peoples-homeless-male.jpg',
    'https://images.pexels.com/photos/1020016/pexels-photo-1020016.jpeg'
]
encoded_images=[]
for url in image_urls:
    encoded_images.append(base64.b64encode(requests.get(url).content).decode("utf-8"))

user_query="describe the photo"
for i in range(len(encoded_images)):
    image=encoded_images[i]
    response=generate_model_response(image, user_query)
    print(f"description for image {i+1} : {response}")