# API Calling to ChatGPT

🔗 **GitHub Repository:**  
https://github.com/gretcb/API-Calling-to-ChatGPT

Generate SEO-friendly product listings automatically using the OpenAI Vision API and Python.

## Features

- Analyze product images with GPT Vision
- Generate SEO-friendly product listings
- Process multiple products automatically
- Export results to JSON
- Handle API and file errors

## Technologies

- Python
- OpenAI API
- GPT-4.1-mini
- Hugging Face Datasets
- Pandas
- python-dotenv

## Installation

```bash
pip install openai python-dotenv datasets pandas requests pillow
```

Create a `.env` file:

```text
OPENAI_API_KEY=your_api_key_here
```

## Run

```bash
python product_listing_generator.py
```

The generated listings are saved in:

```text
output/generated_listings.json
```
## Example Output

Successful generation of product listings for three products.

## Error Handling

The application validates image paths before calling the API and continues processing the remaining products if an image is missing.

Example:

![Error Handling](images/error_handling_example.png)

## Successful Execution

The application successfully generated product listings for three different products.

![Successful Run](images/examplelist.png)