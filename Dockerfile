FROM python:3.11-slim
WORKDIR /app
COPY requirements*.txt ./
RUN pip install --no-cache-dir -r requirements.txt
COPY . .
RUN useradd -m nutrition && mkdir -p .cache && chown nutrition .cache && chmod a+r nutrition_models.npz usda_master.csv photo_model/food_v1.tflite
USER nutrition
CMD ["python","-m","uvicorn","app:app","--host","0.0.0.0","--port","8001"]
