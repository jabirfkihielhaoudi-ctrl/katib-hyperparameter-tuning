FROM python:3.11-slim

WORKDIR /app

RUN pip install --no-cache-dir scikit-learn==1.5.2

COPY train.py /app/train.py

CMD ["python", "/app/train.py"]
