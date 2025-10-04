import base64
import os

import requests
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()
runpod_endpoint_id = os.environ.get("RUNPOD_ENDPOINT_ID")
runpod_api_key = os.environ.get("RUNPOD_API_KEY")


def encode_image(image_path):
    with open(image_path, "rb") as image_file:
        return base64.b64encode(image_file.read()).decode("utf-8")


def encode_image_from_google_drive(file_path):
    file_id = file_path.split("/")[-1]
    direct_url = f"https://drive.google.com/uc?export=download&id={file_id}"
    response = requests.get(direct_url)
    encoded_image = base64.b64encode(response.content).decode("utf-8")
    return encoded_image


local_image_path = "white_house.jpg"
base64_image = encode_image(local_image_path)
gdrive_image_path = "https://drive.google.com/file/d/1Dy3Hmyd5zx4oMjgiG_YQRBxwjl2ejUDo"
gdrive_image_path = encode_image_from_google_drive(gdrive_image_path)


client = OpenAI(
    api_key=runpod_api_key,
    base_url=f"https://api.runpod.ai/v2/{runpod_endpoint_id}/openai/v1",
)

images_dict = {
    # "white_house": "https://upload.wikimedia.org/wikipedia/commons/1/1d/White_House_north_and_south_sides.jpg",
    # "niagara_falls": "https://upload.wikimedia.org/wikipedia/commons/a/ab/3Falls_Niagara.jpg",
    # "wisconsin_madison": "https://upload.wikimedia.org/wikipedia/commons/thumb/d/dd/Gfp-wisconsin-madison-the-nature-boardwalk.jpg/2560px-Gfp-wisconsin-madison-the-nature-boardwalk.jpg",
    # "local_image": f"data:image/jpeg;base64,{base64_image}",
    "drive_image": f"data:image/jpeg;base64,{gdrive_image_path}",
}


def generate_caption(image_path):
    messages = [
        {
            "role": "system",
            "content": "You are a helpful assistant who helps with writing instagram captions",
        },
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "Help me write a caption for this image."},
                {
                    "type": "image_url",
                    "image_url": {
                        "url": image_path,
                    },
                },
            ],
        },
    ]

    response = client.chat.completions.create(
        model="neochen1024/llama-joycaption-beta-one-hf-llava-fp8-dynamic",
        messages=messages,
        max_tokens=100,
    )

    print(response.choices[0].message.content)


if __name__ == "__main__":
    count = 0
    for image_name, image_path in images_dict.items():
        print(f"{count + 1}: Generating caption for {image_name}")
        generate_caption(image_path)
        print("\n")
        count += 1
