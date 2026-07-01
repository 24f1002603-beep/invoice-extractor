from fastapi import FastAPI
from pydantic import BaseModel
import ollama
import json

app = FastAPI()


class InvoiceRequest(BaseModel):
    text: str


class InvoiceResponse(BaseModel):
    vendor: str
    amount: float
    currency: str
    date: str


@app.post("/extract", response_model=InvoiceResponse)
def extract(req: InvoiceRequest):

    prompt = f"""
Extract these fields from the invoice.

Return ONLY valid JSON.

Fields:

vendor
amount
currency
date

Rules:

- currency must be a 3-letter uppercase code
- amount must be a number
- date must be YYYY-MM-DD

Invoice:

{req.text}
"""

    try:
        response = ollama.chat(
            model="llama3.2",
            messages=[
                {
                    "role": "user",
                    "content": prompt
                }
            ]
        )

        data = json.loads(response["message"]["content"])

        return InvoiceResponse(
            vendor=data["vendor"],
            amount=float(data["amount"]),
            currency=data["currency"].upper(),
            date=data["date"]
        )

    except Exception:

        return InvoiceResponse(
            vendor="",
            amount=0,
            currency="",
            date=""
        )