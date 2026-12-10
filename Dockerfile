FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1

RUN useradd --create-home --uid 10001 dossier
WORKDIR /app
COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install .

USER dossier
WORKDIR /home/dossier
# Run folders land here; mount a volume to keep them.
VOLUME ["/home/dossier/runs"]

ENTRYPOINT ["dossier"]
CMD ["demo"]
