# KokoroDoki Docker Setup

## Prerequisites

* **NVIDIA GPU Drivers**
  Ensure that your system has a compatible NVIDIA driver installed.

  Run the following command to verify:

  ```bash
  nvidia-smi
  ```

  Make sure the reported **CUDA Version** is **≥ 12.8**.

* **Docker**
  Install Docker if it isn't already installed:
  [https://docs.docker.com/get-docker/](https://docs.docker.com/get-docker/)

## Setup

### 1. Install NVIDIA Container Toolkit

Follow the official installation and configuration guides:

* **Installation**:
  [NVIDIA Container Toolkit Installation Guide](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html)

* **Configuration**:
  [Configuration Guide](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html#configuration)

### 2. Verify NVIDIA Container Runtime

Run a sample workload to test your setup:
[NVIDIA Sample Workload Guide](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/sample-workload.html)


If you encounter the error like this:
```
Failed to initialize NVML: Unknown Error
```

This workaround may help:
👉 [GitHub Issue #381 - Comment](https://github.com/NVIDIA/nvidia-container-toolkit/issues/381#issuecomment-1970824522)

After applying the workaround, run the following command to verify it's working:
```bash
docker run --rm --runtime=nvidia --device=nvidia.com/gpu=all ubuntu nvidia-smi
```

## Docker Compose Configuration

Run the commands below from the repository's `docker/` directory (`cd docker`).
Depending on whether you applied the NVML fix mentioned above:

* **If you applied the fix**:

  ```bash
  cp docker-compose-v2.yml docker-compose.yml
  chmod +x run.sh
  ```

* **Otherwise**:

  ```bash
  cp docker-compose-v1.yml docker-compose.yml
  chmod +x run.sh
  ```

The compose files set `security_opt: label=disable` because SELinux (Fedora) otherwise blocks the container from the host's sound and display sockets.

Docker creates root-owned directories in place of missing mounted files. On hosts without `/etc/asound.conf` (Debian, Ubuntu), create it before the first run:
```bash
sudo touch /etc/asound.conf
```
If a run already made it a directory, remove it first with `sudo rmdir /etc/asound.conf`.
Sound also needs PulseAudio or PipeWire's `pipewire-pulse` running (`ls $XDG_RUNTIME_DIR/pulse/native`), and a host with no `/dev/snd` (a server or VM) can't start these services.

## Running the Application

### Console Mode

```bash
docker compose build kdoki
./run.sh kdoki -d
docker attach <container_name>
```

### GUI Mode

Make X server available to Docker:
```bash
xhost +local:docker
```

Then run:
```bash
docker compose build kdoki_gui
./run.sh kdoki_gui
```

### Daemon Mode

```bash
python3 -m venv mvenv
source mvenv/bin/activate
pip install rich

docker compose build kdoki_daemon
./run.sh kdoki_daemon
```

You can send clipboard content to the daemon with the `doki` client (port `6155`).
The port is published on `127.0.0.1` only: the daemon has no authentication, so it
must not be reachable from the network.

Example:

1. Copy some text like:
   ```
   This is a test.
   ```

2. Run:
   ```bash
   source mvenv/bin/activate
   cd ..  # the repository root
   PYTHONPATH=src python3 -m kokorodoki.client --port 6155
   PYTHONPATH=src python3 -m kokorodoki.client -h
   ```

### Generate an Audio File from Text

Place the text you want to convert into input/input.txt.
Use the following command to generate the output file:
```bash
INPUT_FILE=input.txt OUTPUT_FILE=output.wav ./run.sh kdoki_gen
```
This will produce the audio file at: output/output.wav
