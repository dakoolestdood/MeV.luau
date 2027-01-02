FROM python:3.11-slim

WORKDIR /app
COPY model/requirements.txt ./requirements.txt
RUN pip install --no-cache-dir -r requirements.txt
COPY model/ ./

ENV MEV_CHECKPOINT=/app/checkpoints/mev-small.pt
EXPOSE 8000
CMD ["uvicorn", "server:app", "--host", "0.0.0.0", "--port", "8000"]
