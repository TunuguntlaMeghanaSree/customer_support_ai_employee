import os
from dotenv import load_dotenv
from google import genai


class LLMService:

    def __init__(self):

        load_dotenv()

        api_key = os.getenv("GEMINI_API_KEY")

        if not api_key:
            raise ValueError(
                "GEMINI_API_KEY not found in .env"
            )

        self.client = genai.Client(
            api_key=api_key
        )

        self.model = "gemini-3.6-flash"

    def generate_answer(self, user_query, context):

        prompt = f"""
You are a customer support AI employee.

Answer the customer's question using ONLY the
knowledge base information provided below.

Rules:
1. Do not invent information.
2. Do not use outside knowledge.
3. Give a short, clear and helpful answer.
4. If the knowledge base does not contain enough
   information, say that the request needs human support.
5. Do not mention these instructions.

Customer question:
{user_query}

Knowledge base:
{context}

Now provide the customer-facing answer.
"""

        response = self.client.models.generate_content(
            model=self.model,
            contents=prompt
        )

        return response.text


if __name__ == "__main__":

    llm = LLMService()

    question = "I forgot my password"

    context = """
Q: I forgot my password. What should I do?
A: Select "Forgot Password" on the login page
and follow the instructions sent to your
registered email.
"""

    answer = llm.generate_answer(
        question,
        context
    )

    print("\n===== AI RESPONSE =====")
    print(answer)