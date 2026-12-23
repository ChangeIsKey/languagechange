FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HOME=/home/appuser \
    HF_HOME=/home/appuser/.cache/huggingface \
    PYTHONPATH=/app

RUN useradd --create-home --uid 1000 appuser
WORKDIR /app

COPY pyproject.toml README.md LICENSE ./
COPY languagechange ./languagechange
RUN pip install --no-cache-dir '.[ui]' langchain-groq \
    && python -m spacy download en_core_web_sm

COPY ui ./ui
COPY .streamlit ./.streamlit
ENV LANGUAGECHANGE_LOCAL_PATHS=false
USER appuser
EXPOSE 7860
CMD ["python", "-m", "streamlit", "run", "ui/app.py", "--server.address=0.0.0.0", "--server.port=7860", "--server.headless=true"]
