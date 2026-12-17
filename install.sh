#!/usr/bin/env bash
# Installs Aertak Reality Studio into this folder, with a Python of its own (runtime/python).
# It needs no admin rights and changes nothing outside the folder.
#
#   ./install.sh [--dev]      --dev adds the test tools
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")"
export PYTHONNOUSERSITE=1       # Or pip would replace the user's own packages in ~/.local.

# https://github.com/astral-sh/python-build-standalone: a full CPython that runs from any folder.
python_version=3.11.18
python_release=20261215
python_sha256_x86_64=5f30d27b1b62ad31d6a229d8da25a8d331fecde5ee64f8aef0ed53be0dadd0a3
python_sha256_aarch64=d7724ebe89a9e37ebd1e973f618c691dc434dd588994b41847215689a2e3bba0
glibc_needed=2.34          # what SlangPy is built for

fail() { printf '%s\n' "$@" >&2; exit 1; }

target=.
for option in "$@"; do
    case "$option" in
        --dev) target=".[dev]" ;;
        *) fail "Unknown option: $option" "Use: ./install.sh [--dev]" ;;
    esac
done

# The system

[ "$(uname -s)" = Linux ] || fail "install.sh is for Linux. On Windows run install.bat."
arch=$(uname -m)
case "$arch" in
    x86_64) sha256=$python_sha256_x86_64 ;;
    aarch64) sha256=$python_sha256_aarch64 ;;
    *) fail "There are no packages for this processor: $arch (x86_64 and aarch64 work)." ;;
esac
glibc=$(getconf GNU_LIBC_VERSION 2>/dev/null | cut -d' ' -f2) || true
[ -n "$glibc" ] || fail "This Linux has no glibc, which the packages need."
[ "$(printf '%s\n' "$glibc_needed" "$glibc" | sort -V | head -n1)" = "$glibc_needed" ] ||
    fail "This Linux is too old: glibc $glibc, and $glibc_needed is needed (Ubuntu 22.04, Debian 12, Fedora 35 or later)."

# Its libraries: found now, not after the downloads. Each with its package for apt, dnf, pacman and zypper.

libraries="
libatomic.so.1    libatomic1    libatomic      gcc-libs           libatomic1
libX11.so.6       libx11-6      libX11         libx11             libX11-6
libXext.so.6      libxext6      libXext        libxext            libXext6
libXrandr.so.2    libxrandr2    libXrandr      libxrandr          libXrandr2
libXinerama.so.1  libxinerama1  libXinerama    libxinerama        libXinerama1
libXcursor.so.1   libxcursor1   libXcursor     libxcursor         libXcursor1
libXi.so.6        libxi6        libXi          libxi              libXi6
libvulkan.so.1    libvulkan1    vulkan-loader  vulkan-icd-loader  libvulkan1
"
if command -v apt-get >/dev/null; then column=2 install="sudo apt install"
elif command -v dnf >/dev/null; then column=3 install="sudo dnf install"
elif command -v pacman >/dev/null; then column=4 install="sudo pacman -S"
elif command -v zypper >/dev/null; then column=5 install="sudo zypper install"
else column=1 install=""
fi
if known=$(PATH="$PATH:/sbin:/usr/sbin" ldconfig -p 2>/dev/null); then
    missing=$(while read -r library packages; do
        [ -n "$library" ] || continue
        grep -qF "$library " <<<"$known" || echo "$library $packages"
    done <<<"$libraries" | awk -v c=$column '{ printf " %s", $c }')
    if [ -n "$missing" ]; then
        [ -n "$install" ] || fail "These system libraries are missing:$missing"
        fail "Some system libraries are missing. Install them, then run install.sh again:" "" "    $install$missing"
    fi
fi

# Python

python=runtime/python/bin/python3
if [ ! -x "$python" ]; then
    name="cpython-$python_version+$python_release-$arch-unknown-linux-gnu-install_only_stripped.tar.gz"
    url="https://github.com/astral-sh/python-build-standalone/releases/download/$python_release/${name/+/%2B}"
    mkdir -p runtime
    work=$(mktemp -d runtime/download.XXXXXX)
    trap 'rm -rf "$work"' EXIT
    echo "Downloading Python $python_version"
    if command -v curl >/dev/null; then curl -fL --retry 3 --progress-bar -o "$work/python.tar.gz" "$url"
    elif command -v wget >/dev/null; then wget -q -O "$work/python.tar.gz" "$url"
    else fail "curl or wget is needed to download Python."
    fi
    echo "$sha256  $work/python.tar.gz" | sha256sum -c --quiet || fail "The download of Python is damaged: run install.sh again."
    tar -xzf "$work/python.tar.gz" -C "$work"
    rm -rf runtime/python
    mv "$work/python" runtime/python
fi

# The packages

"$python" -m pip install --disable-pip-version-check --no-warn-script-location \
    -c installer/requirements-linux.lock -e "$target"

"$python" - <<'PYTHON'
import slangpy
print("\nAertak is installed, with SlangPy", slangpy.__version__)
try:
    cards = [a.name for a in slangpy.Device.enumerate_adapters(slangpy.DeviceType.vulkan)]
except Exception:
    cards = []
real = [name for name in cards if "llvmpipe" not in name]
if real:
    print("Graphics cards with Vulkan:", ", ".join(real))
else:
    print("No graphics card with Vulkan was found. Install its driver: NVIDIA's own for an NVIDIA card,\n"
          "Mesa's Vulkan drivers for AMD and Intel (mesa-vulkan-drivers on Ubuntu, Debian and Fedora).")
PYTHON
command -v zenity >/dev/null || command -v kdialog >/dev/null ||
    echo "To choose folders and files in a window, also install zenity (or kdialog, on KDE)."
echo "Start it with ./start-aertak.sh"
