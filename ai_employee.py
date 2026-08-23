import sys
import os

# Allow imports from rag folder
sys.path.append(
    os.path.join(os.path.dirname(__file__), "rag")
)

from retriever import RAGRetriever
from classifier import TicketClassifier
from llm_service import LLMService


class AIEmployee:

    def __init__(self):

        print("Initializing AI Employee...")

        # RAG
        self.retriever = RAGRetriever(
            knowledge_base_path="knowledge_base"
        )

        # Classifier
        self.classifier = TicketClassifier()

        # Gemini LLM
        self.llm = LLMService()

        print("AI Employee is ready!")

    def process_query(self, query):

        # --------------------------------
        # 1. CLASSIFY
        # --------------------------------

        classification = self.classifier.classify(query)

        category = classification["category"]
        category_similarity = classification["confidence"]

        # --------------------------------
        # 2. RAG RETRIEVAL
        # --------------------------------

        confidence_result = self.retriever.check_confidence(
            query,
            threshold=0.60
        )

        retrieval_confidence = confidence_result["confidence"]

        # --------------------------------
        # 3. LOW CONFIDENCE → ESCALATE
        # --------------------------------

        if confidence_result["should_escalate"]:

            return {
                "status": "escalate",
                "category": "Out of Scope",
                "category_similarity": category_similarity,
                "retrieval_confidence": retrieval_confidence,
                "message": (
                    "I couldn't find enough relevant information "
                    "in the support knowledge base to answer "
                    "this question reliably."
                ),
                "reason": (
                    "Low retrieval confidence. "
                    "The question requires human support."
                )
            }

        # --------------------------------
        # 4. GET RELEVANT KNOWLEDGE
        # --------------------------------

        results = self.retriever.retrieve(
            query,
            top_k=1
        )

        context = results[0]["document"]

        # --------------------------------
        # 5. GENERATE AI ANSWER
        # --------------------------------

        answer = self.llm.generate_answer(
            query,
            context
        )

        # --------------------------------
        # 6. RETURN FINAL RESULT
        # --------------------------------

        return {
            "status": "answered",
            "category": category,
            "category_similarity": category_similarity,
            "retrieval_confidence": retrieval_confidence,
            "answer": answer,
            "source": context
        }


if __name__ == "__main__":

    employee = AIEmployee()

    while True:

        query = input(
            "\nCustomer question (or 'exit'): "
        )

        if query.lower() == "exit":
            break

        result = employee.process_query(query)

        print("\n===================================")

        print("Status:", result["status"])

        print("Category:", result["category"])

        print(
            "Category Similarity:",
            round(
                result["category_similarity"] * 100,
                2
            ),
            "%"
        )

        print(
            "Retrieval Confidence:",
            round(
                result["retrieval_confidence"] * 100,
                2
            ),
            "%"
        )

        if result["status"] == "answered":

            print("\n🤖 AI Answer:")
            print(result["answer"])

            print("\n📚 Source:")
            print(result["source"])

        else:

            print("\n⚠️ HUMAN ESCALATION")

            print("\nReason:")
            print(result["reason"])

            print("\nMessage:")
            print(result["message"])

        print("===================================")