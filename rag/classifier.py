from sentence_transformers import SentenceTransformer
import numpy as np


class TicketClassifier:

    def __init__(self):

        self.model = SentenceTransformer("all-MiniLM-L6-v2")

        self.categories = {
            "Billing": [
                "payment",
                "billing",
                "invoice",
                "charged",
                "subscription",
                "refund",
                "payment method",
                "billing problem",
                "why was I charged twice"
            ],

            "Technical": [
                "application is not working",
                "technical problem",
                "error",
                "dashboard error",
                "website not loading",
                "browser problem",
                "application problem"
            ],

            "Account Access": [
                "forgot password",
                "password reset",
                "cannot login",
                "can't login",
                "account locked",
                "login problem",
                "change email",
                "two factor authentication"
            ]
        }

        # Create embeddings for every example
        self.example_embeddings = {}

        for category, examples in self.categories.items():

            embeddings = self.model.encode(
                examples,
                convert_to_numpy=True
            )

            self.example_embeddings[category] = embeddings

    def classify(self, query):

        query_embedding = self.model.encode(
            query,
            convert_to_numpy=True
        )

        best_category = None
        best_score = -1
        best_example = None

        for category, embeddings in self.example_embeddings.items():

            for i, embedding in enumerate(embeddings):

                similarity = np.dot(
                    query_embedding,
                    embedding
                ) / (
                    np.linalg.norm(query_embedding)
                    * np.linalg.norm(embedding)
                )

                if similarity > best_score:

                    best_score = similarity
                    best_category = category
                    best_example = self.categories[category][i]

        return {
            "category": best_category,
            "confidence": float(best_score),
            "matched_example": best_example
        }


if __name__ == "__main__":

    classifier = TicketClassifier()

    print("\nTicket Classifier Ready!")

    while True:

        query = input("\nEnter customer message (or 'exit'): ")

        if query.lower() == "exit":
            break

        result = classifier.classify(query)

        print("\nCategory:", result["category"])

        print(
            "Similarity:",
            round(result["confidence"] * 100, 2),
            "%"
        )

        print(
            "Matched example:",
            result["matched_example"]
        )