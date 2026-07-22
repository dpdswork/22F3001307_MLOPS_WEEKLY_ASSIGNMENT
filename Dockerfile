FROM python:3.12-slim

WORKDIR /app

# Install dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy project files
COPY . .

# -------------------------------------------------------
# MLflow tracking URI passed during docker build
# Example:
# docker build \
#   --build-arg MLFLOW_TRACKING_URI=http://34.xxx.xxx.xxx:5000 \
#   -t iris-api:v2 .
# -------------------------------------------------------

ARG MLFLOW_TRACKING_URI
ENV MLFLOW_TRACKING_URI=${MLFLOW_TRACKING_URI}

# Download latest registered model into /app/model
RUN python download_model.py

EXPOSE 8000

CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]
