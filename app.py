from flask import Flask, render_template, request, jsonify
from ai_employee import AIEmployee
import uuid

app = Flask(__name__)

# Initialize AI Employee
employee = AIEmployee()


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/ask", methods=["POST"])
def ask():

    data = request.get_json()

    query = data.get("query", "").strip()

    if not query:

        return jsonify({
            "status": "error",
            "message": "Please enter a question."
        }), 400

    try:

        result = employee.process_query(query)

        return jsonify(result)

    except Exception as e:

        print("Error:", e)

        return jsonify({
            "status": "error",
            "message": "Something went wrong while processing your request."
        }), 500


# ==========================================
# CREATE SUPPORT TICKET
# ==========================================

@app.route("/create-ticket", methods=["POST"])
def create_ticket():

    try:

        data = request.get_json()

        message = data.get(
            "message",
            "Customer request requires human support."
        )

        ticket_id = "TKT-" + str(uuid.uuid4())[:8].upper()

        print("\n🎫 SUPPORT TICKET CREATED")
        print("Ticket ID:", ticket_id)
        print("Message:", message)

        return jsonify({
            "status": "created",
            "ticket_id": ticket_id,
            "message": "Support ticket created successfully."
        })

    except Exception as e:

        print("Ticket Error:", e)

        return jsonify({
            "status": "error",
            "message": "Unable to create support ticket."
        }), 500


if __name__ == "__main__":

    app.run(
        debug=True,
        host="127.0.0.1",
        port=5000
    )