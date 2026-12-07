FROM python:3.11-slim

WORKDIR /app
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu
COPY pyproject.toml README.md ./
COPY fraudlab ./fraudlab
RUN pip install --no-cache-dir ".[serve]"
COPY models ./models

EXPOSE 8000
CMD ["uvicorn", "fraudlab.serve:app", "--host", "0.0.0.0", "--port", "8000"]
