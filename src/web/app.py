from fastapi import FastAPI

from web.predict_router import predict_router

app = FastAPI()


app.include_router(predict_router)


def run_app():
    import uvicorn

    uvicorn.run("web.app:app", port=8000)
