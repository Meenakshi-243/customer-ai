import os
from dotenv import load_dotenv
from openrouter import OpenRouter

# Load API key from .env
load_dotenv()

api_key = os.getenv("OPENROUTER_API_KEY")

if not api_key:
    raise ValueError(
        "OPENROUTER_API_KEY is not set."
    )

# Create OpenRouter client
client = OpenRouter(
    api_key=api_key
)


def ask_llm(question):

    response = client.chat.send(
        model="openrouter/free",
        messages=[
            {
                "role": "user",
                "content": question
            }
        ]
    )

    return response.choices[0].message.content


# Test the LLM
if __name__ == "__main__":

    question = input("\nAsk the AI: ")

    answer = ask_llm(question)

    print("\nAI Response:")
    print(answer)