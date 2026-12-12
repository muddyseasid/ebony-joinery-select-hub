FROM python:3.11-slim

WORKDIR /app

COPY src /app/src
COPY config /app/config
COPY docs /app/docs
COPY README.md pyproject.toml requirements.txt /app/

COPY tests ./tests

ENV PYTHONPATH=/app/src \
    PYTHONUNBUFFERED=1

EXPOSE 8000

CMD ["python3", "-m", "ebony_joinery_select", "serve", "--host", "0.0.0.0", "--port", "8000"]
