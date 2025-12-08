from pydantic import BaseModel


class PredictRequest(BaseModel):
    title: str


class PredictResponse(BaseModel):
    label: str
    title: str
