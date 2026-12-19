#!/usr/bin/env bash
# Prints the board's hardware/software state for the experiment record. Read-only, no root needed.
set -uo pipefail

echo "time: $(date '+%F %T %Z')  host: $(hostname)  user: $(whoami)"
echo "model: $(tr -d '\0' < /proc/device-tree/model 2>/dev/null)"
echo "l4t: $(head -1 /etc/nv_tegra_release 2>/dev/null)"
echo "os: $(. /etc/os-release && echo "$PRETTY_NAME")  kernel: $(uname -r)"
echo "jetpack: $(dpkg-query -W -f='${Version}' nvidia-jetpack 2>/dev/null)"
echo "cuda: $(/usr/local/cuda/bin/nvcc --version | sed -n 's/^.*release //p')"
echo "driver: $(nvidia-smi 2>/dev/null | sed -n '2p' | grep -oE 'Driver Version: [0-9.]+' | head -1)"
echo "cudnn: $(dpkg-query -W -f='${Version}' libcudnn9-cuda-13 2>/dev/null || dpkg-query -W -f='${Version}' libcudnn9-cuda-12 2>/dev/null)  tensorrt: $(dpkg-query -W -f='${Version}' tensorrt 2>/dev/null)"
echo "cpu: $(nproc) cores; mem available: $(awk '/MemAvailable/ {printf "%.0f GiB", $2/1048576}' /proc/meminfo); root disk free: $(df -h --output=avail / | tail -1 | tr -d ' ')"
echo "logged in: $(who | awk '{print $1}' | sort | uniq -c | awk '{printf "%s x%s; ", $2, $1}')"
echo "gpu load: $(cat /sys/devices/platform/bus@0/17000000.gpu/load 2>/dev/null)"
echo "top cpu users: $(ps -eo user,pcpu,comm --sort=-pcpu | awk 'NR>1 && NR<=6 {printf "%s:%s(%s%%); ", $1, $3, $2}')"
