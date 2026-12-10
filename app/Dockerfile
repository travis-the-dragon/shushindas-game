FROM python:3.12-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir gunicorn -r requirements.txt
COPY . .
ENV PORT=8080
# Needs OPENAI_API_KEY, WANDB_API_KEY and WANDB_ENTITY at runtime.
CMD exec gunicorn --bind :$PORT --workers 1 --threads 8 app:app
