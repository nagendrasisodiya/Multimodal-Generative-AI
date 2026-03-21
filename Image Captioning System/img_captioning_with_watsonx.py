import base64
import os

import requests
from dotenv import load_dotenv
from ibm_watsonx_ai import Credentials, APIClient
from ibm_watsonx_ai.foundation_models import ModelInference
from ibm_watsonx_ai.foundation_models.schema import TextChatParameters

load_dotenv(dotenv_path=r"D:\WrokSpace\GEN-AI\Multimodal-Generative-AI\.env")

credentials=Credentials(
    url="https://eu-de.ml.cloud.ibm.com",
    api_key=os.getenv("WATSONX_API_KEY")
)
#
# client=APIClient(credentials)
# print(client.foundation_models.TextModels.show())

project_id=os.getenv("WATSONX_PROJECT_ID")
params=TextChatParameters(
    temperature=0.2,
    top_p=0.5
)
model_id = 'mistralai/mistral-small-3-1-24b-instruct-2503'

model=ModelInference(
    model_id=model_id,
    credentials=credentials,
    project_id=project_id,
    params=params
)

url_image_1 = 'https://cf-courses-data.s3.us.cloud-object-storage.appdomain.cloud/5uo16pKhdB1f2Vz7H8Utkg/image-1.png'
url_image_2 = 'https://cf-courses-data.s3.us.cloud-object-storage.appdomain.cloud/fsuegY1q_OxKIxNhf6zeYg/image-2.png'
url_image_3 = 'https://cf-courses-data.s3.us.cloud-object-storage.appdomain.cloud/KCh_pM9BVWq_ZdzIBIA9Fw/image-3.png'
url_image_4 = 'https://cf-courses-data.s3.us.cloud-object-storage.appdomain.cloud/VaaYLw52RaykwrE3jpFv7g/image-4.png'

image_urls = [url_image_1, url_image_2, url_image_3, url_image_4]


def encode_img_to_base64(images_urls):
    encoded_images=[]
    for url in images_urls:
        response=requests.get(url)
        if response.status_code==200:
            encoded_image=base64.b64encode(response.content).decode("utf-8")
            encoded_images.append(encoded_image)
        else:
            print(f"failed to fetch image from {url} (status code:{response.status_code}")
            encoded_images.append(None)
    return encoded_images


encoded_images=encode_img_to_base64(image_urls)


def generate_model_response(encoded_image, query,
                            assistant_prompt="You are a helpful assistant.Answer the following"
                                             " user query in 1 or 2 sentences: "):
    message=[
        {
            "role":"user",
            "content":[
                {
                    "type":"text",
                    "text":assistant_prompt+query
                },
                {
                    "type":"image_url",
                    "image_url":{
                        "url": f"data:image/jpeg;base64,{encoded_image}"
                    }
                }
            ]
        }
    ]
    response=model.chat(messages=message)
    return response['choices'][0]['message']['content']


query=["How many cars are in this image?", "How severe is the damage in this image?", "How much sodium is in this product?"]
for i in range(min(len(encoded_images), len(query))):
    image=encoded_images[i]
    user_query=query[i]
    response=generate_model_response(image, user_query)
    print(f"Description for image {i + 1}: {response}\n\n")