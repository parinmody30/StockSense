from fastapi import APIRouter
from pydantic import BaseModel

from services.inference import get_predictions
from services.data_service import get_realtime_price

router = APIRouter()


class RequestModel(BaseModel):
    company: str


@router.post("/api/predict")
def predict(data: RequestModel):
    try:
        company = data.company.upper()

        # 🔹 realtime
        realtime = get_realtime_price(company)

        # 🔹 predictions
        predictions = get_predictions(company)

        return {
            "company": company,
            "ticker": f"{company}.NS",
            "realtime": realtime,
            "predictions": predictions
        }

    except Exception as e:
        print("API ERROR:", e)
        return {
            "error": str(e),
            "predictions": {}
        }