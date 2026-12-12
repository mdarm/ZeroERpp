FROM python:3.10-slim-bookworm

COPY requirements.txt /tmp/requirements.txt

# Only pyjedai.matching is used. Its imports are pinned in requirements.txt
# so schema matching and GPU embedding packages stay out of this image.
RUN apt-get update \
    && apt-get install -y --no-install-recommends build-essential libgomp1 libstdc++6 \
    && python -m pip install --no-cache-dir -r /tmp/requirements.txt \
    && python -m pip install --no-cache-dir --no-deps pyjedai==0.3.6 \
    && apt-get purge -y --auto-remove build-essential \
    && rm -rf /var/lib/apt/lists/* /tmp/requirements.txt

WORKDIR /app
ENV PYTHONUNBUFFERED=1 \
    MPLCONFIGDIR=/tmp/matplotlib

CMD ["bash"]
