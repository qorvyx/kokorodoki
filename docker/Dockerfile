FROM nvidia/cuda:12.8.0-cudnn-runtime-ubuntu24.04

# From libegl1 on: what Qt (the GUI service) loads, i.e. EGL, fonts, D-Bus,
# xkbcommon and the X11/xcb and Wayland client libraries of its platform plugins
RUN apt-get update && apt-get install -y \
    python3.12 \
    python3.12-dev \
    python3.12-venv \
    portaudio19-dev \
    espeak \
    libreadline-dev libncurses-dev pulseaudio-utils \
    build-essential \
    git \
    libegl1 libgl1 libfontconfig1 libdbus-1-3 libxkbcommon0 libxkbcommon-x11-0 \
    libxcb-cursor0 libxcb-icccm4 libxcb-image0 libxcb-keysyms1 libxcb-randr0 \
    libxcb-render-util0 libxcb-shape0 libxcb-xinerama0 libxcb-xkb1 \
    libwayland-client0 libwayland-cursor0 libwayland-egl1 fonts-dejavu-core \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /root/.local/bin

# Install the dependencies first so code changes don't reinstall them
COPY docker/requirements.txt kdoki/requirements.txt

WORKDIR /root/.venvs
RUN python3.12 -m venv kdvenv
RUN /bin/bash -c "source kdvenv/bin/activate && pip install --no-cache-dir --upgrade pip && pip install --no-cache-dir -r /root/.local/bin/kdoki/requirements.txt"

COPY . /root/.local/bin/kdoki

# Run the package from source; the dependencies are already in the venv
ENV PYTHONPATH=/root/.local/bin/kdoki/src

RUN /root/.venvs/kdvenv/bin/python3.12 -m kokorodoki --setup

# Print logs as they happen (docker logs shows nothing from the daemon otherwise)
ENV PYTHONUNBUFFERED=1

COPY ./docker/entrypoint.sh /root/
RUN chmod +x /root/entrypoint.sh

ENTRYPOINT ["/root/entrypoint.sh"]
CMD []

