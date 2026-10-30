FROM nvidia/cuda:12.8.0-cudnn-runtime-ubuntu24.04

RUN apt-get update && apt-get install -y \
    python3.12 \
    python3.12-dev \
    python3.12-venv \
    python3-tk \
    portaudio19-dev \
    espeak \
    libreadline-dev libncurses-dev pulseaudio-utils \
    build-essential \
    git \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /root/.local/bin

# Install the dependencies first so code changes don't reinstall them
COPY requirements.txt kdoki/requirements.txt

WORKDIR /root/.venvs
RUN python3.12 -m venv kdvenv
RUN /bin/bash -c "source kdvenv/bin/activate && pip install --no-cache-dir --upgrade pip && pip install --no-cache-dir -r /root/.local/bin/kdoki/requirements.txt"

COPY . /root/.local/bin/kdoki

RUN /root/.venvs/kdvenv/bin/python3.12 /root/.local/bin/kdoki/src/main.py --setup

# Print logs as they happen (docker logs shows nothing from the daemon otherwise)
ENV PYTHONUNBUFFERED=1

COPY ./docker/entrypoint.sh /root/
RUN chmod +x /root/entrypoint.sh

ENTRYPOINT ["/root/entrypoint.sh"]
CMD []

