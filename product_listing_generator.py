import os
import base64
import json

from dotenv import load_dotenv
from openai import OpenAI

# Load variables from the .env file
load_dotenv()

# Read the API key
api_key = os.getenv("OPENAI_API_KEY")

# Stop the program if the key is missing
if not api_key:
    raise ValueError("OPENAI_API_KEY not found in .env file")

# Create the OpenAI client
client = OpenAI(api_key=api_key)

print("OpenAI client created successfully!")

# -------------------------------------------------
# TEST: Verify that the OpenAI API connection works
# -------------------------------------------------

# response = client.responses.create(
#     model="gpt-4.1-mini",
#     input="Hello! Tell me one fun fact about Hansel and Gretel fairytale."
# )

# print("\n=== API CONNECTION TEST ===")
# print(response.output_text)

# -------------------------------------------------
# DATASET LOADING TEST
# Try to load product data from Hugging Face.
# The local book images remain the main dataset used
# to generate the final product listings.
# -------------------------------------------------

try:
    from datasets import load_dataset
    import pandas as pd

    print("\nLoading Hugging Face dataset...")

    dataset = load_dataset(
        "ashraq/fashion-product-images-small",
        split="train[:10]"
    )

    products_df = pd.DataFrame(dataset)

    print(f"Hugging Face products loaded: {len(products_df)}")
    print(f"Dataset columns: {products_df.columns.tolist()}")

except Exception as error:
    print("\nCould not load the Hugging Face dataset.")
    print(f"Error: {error}")
    print("Continuing with the local book dataset.")

# -------------------------------------------------
# PRODUCT DATA
# -------------------------------------------------

products_data = [
    {
        "id": 1,
        "name": "Hansel y Gretel",
        "price": 19.95,
        "category": "Books",
        "image_path": "images/producto1.png"
    },
    {
        "id": 2,
        "name": "Hansel y Gretel",
        "price": 24.95,
        "category": "Books",
        "image_path": "images/producto2.png"
    },
    {
        "id": 3,
        "name": "The Original Folk & Fairy Tales of the Brothers Grimm",
        "price": 34.95,
        "category": "Books",
        "image_path": "images/producto3.png"
    }
]

print(f"Products prepared: {len(products_data)}")

def encode_image_to_base64(image_path):
    """
    Convert an image into a Base64 string.
    """

    with open(image_path, "rb") as image_file:
        encoded_image = base64.b64encode(
            image_file.read()
        ).decode("utf-8")

    return encoded_image

# ---------------------------------------
# TEST: Encode one image to Base64
# ---------------------------------------

sample_path = products_data[0]["image_path"]

encoded_image = encode_image_to_base64(sample_path)

print(f"\nEncoded image length: {len(encoded_image)} characters")
print(f"Encoded prefix: {encoded_image[:40]}...")

# ---------------------------------------
# PROMPT CREATION FUNCTION
# ---------------------------------------

def create_product_listing_prompt(
    product_name,
    price,
    category,
    additional_info=None
):
    """
    Create a prompt for generating an optimized product listing.
    """

    prompt = f"""
You are a Senior Creative Copywriter working for a leading international advertising agency.

You are an expert in:
- E-commerce
- SEO
- Digital Marketing
- Web Analytics
- Conversion Rate Optimization (CRO)
- Product Marketing

Your objective is to create product listings that increase customer interest and purchase intent while remaining accurate and trustworthy.

Write for online shoppers scanning product pages. Prioritize clarity, readability and purchase intent.

Assume the customer has only a few seconds to decide whether to keep reading.

Analyze both the provided product information and the product image before writing the listing.

Identify colors, materials, typography, illustrations, packaging, design elements and any other visible characteristics that may help create a more accurate product listing.

Product Information:
- Name: {product_name}
- Price: ${price:.2f}
- Category: {category}
{f"- Additional Information: {additional_info}" if additional_info else ""}

Create a product listing that includes:

1. Product Title
- Maximum 60 characters
- Clear, attractive and SEO-friendly

2. Product Description
- Between 120 and 180 words
- Creative but professional
- Persuasive without sounding exaggerated
- Warm, engaging, concise and easy to read
- Highlight benefits, not only features
- Mention only details visible in the image or provided information
- Avoid clichés, excessive hype, forced jokes or overly humorous language

3. Key Features
- Exactly 5 bullet points
- Maximum 90 characters per bullet

4. SEO Keywords
- Between 10 and 15 keywords
- Comma separated
- No repeated keywords

The listing should help customers quickly understand why the product is worth buying while remaining honest and factually accurate.

Use a polished, attention-grabbing tone, but do not make the copy silly, gimmicky or excessively playful.

Return ONLY valid JSON using the following structure:
Do not include markdown, code blocks, explanations or any additional text.

{{
    "title": "...",
    "description": "...",
    "features": [
        "...",
        "...",
        "...",
        "...",
        "..."
    ],
    "keywords": "..."
}}

Do not invent product specifications, authors, publishers, materials, dimensions or features that cannot be confirmed from the image or the provided information.

Never state facts such as edition, publisher, publication date, illustrator or author unless they are clearly visible in the image or explicitly provided as input.

If any information cannot be determined from the image or the provided data, omit it rather than making assumptions.

"""

    return prompt.strip()

# ---------------------------------------
# JSON PARSING FUNCTION
# ---------------------------------------

def parse_json_response(response_text):
    """
    Convert the model response into a Python dictionary.
    Remove Markdown code blocks if the model includes them.
    """

    cleaned_response = response_text.strip()

    if cleaned_response.startswith("```json"):
        cleaned_response = cleaned_response[7:]

    if cleaned_response.startswith("```"):
        cleaned_response = cleaned_response[3:]

    if cleaned_response.endswith("```"):
        cleaned_response = cleaned_response[:-3]

    return json.loads(cleaned_response.strip())

# -------------------------------------------------
# TEST: Prepare the first product
# -------------------------------------------------

product = products_data[0]

print("\n=== FIRST PRODUCT ===")
print(product)

# -------------------------------------------------
# TEST: Generate the prompt
# -------------------------------------------------

prompt = create_product_listing_prompt(
    product_name=product["name"],
    price=product["price"],
    category=product["category"],
    additional_info="Classic fairy-tale book"
)

print("\n=== PROMPT PREVIEW ===")
print(prompt[:700])

# -------------------------------------------------
# TEST: Generate listing for the first product
# -------------------------------------------------

product = products_data[0]

prompt = create_product_listing_prompt(
    product_name=product["name"],
    price=product["price"],
    category=product["category"],
    additional_info="Illustrated fairy-tale book"
)

encoded_image = encode_image_to_base64(product["image_path"])

response = client.responses.create(
    model="gpt-4.1-mini",
    input=[
        {
            "role": "user",
            "content": [
                {
                    "type": "input_text",
                    "text": prompt
                },
                {
                    "type": "input_image",
                    "image_url": f"data:image/jpeg;base64,{encoded_image}"
                }
            ]
        }
    ]
)

print("\n=== GENERATED PRODUCT LISTING ===")
print(response.output_text)

# ---------------------------------------
# TEST: Parse the API Response
# ---------------------------------------

try:
    parsed_listing = parse_json_response(response.output_text)

    print("\n=== PARSED JSON CHECK ===")
    print(f"Title: {parsed_listing['title']}")
    print(f"Features found: {len(parsed_listing['features'])}")
    print("JSON parsed successfully!")

except json.JSONDecodeError as error:
    print("\nJSON parsing failed.")
    print(f"Error: {error}")
    print("Raw response:")
    print(response.output_text)