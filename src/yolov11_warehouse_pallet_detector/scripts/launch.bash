#!/usr/bin/env bash

# Source this file to configure ROS 2 Jazzy, the local .venv PYTHONPATH, and
# Isaac Sim 6.0.0 paths, or execute it to launch a warehouse USD stage.

_yolov11_script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
_yolov11_pkg_dir="$(cd "${_yolov11_script_dir}/.." && pwd)"
_yolov11_ws_dir="$(cd "${_yolov11_pkg_dir}/../.." && pwd)"

export ROS_DISTRO="${ROS_DISTRO:-jazzy}"
export RMW_IMPLEMENTATION="${RMW_IMPLEMENTATION:-rmw_fastrtps_cpp}"
export ROS_DOMAIN_ID="${ROS_DOMAIN_ID:-0}"

export ISAAC_ROS_WS="${ISAAC_ROS_WS:-${HOME}/workspaces/isaac_ros-dev/}"
if [[ -z "${ISAACSIM_PATH:-}" ]] || [[ ! -d "${ISAACSIM_PATH}" ]]; then
    if [[ -d "/mnt/d/isaacsim/isaac-sim-6.0.0" ]]; then
        export ISAACSIM_PATH="/mnt/d/isaacsim/isaac-sim-6.0.0"
    else
        export ISAACSIM_PATH="${ISAACSIM_PATH:-/mnt/d/isaacsim/isaac-sim-6.0.0}"
    fi
fi
export ISAACSIM_PYTHON="${ISAACSIM_PATH}/python.bat"
export ISAACSIM="${ISAACSIM_PATH}/isaac-sim.bat"
export WAREHOUSE_USD="${WAREHOUSE_USD:-/Isaac/Samples/ROS2/Scenario/carter_warehouse_navigation.usd}"

# Source ROS 2 Jazzy and workspace install overlay if present
if [[ -f "/opt/ros/${ROS_DISTRO}/setup.bash" ]]; then
    # shellcheck disable=SC1090
    source "/opt/ros/${ROS_DISTRO}/setup.bash"
fi
if [[ -f "${_yolov11_ws_dir}/install/setup.bash" ]]; then
    # shellcheck disable=SC1090
    source "${_yolov11_ws_dir}/install/setup.bash"
fi

# Prepend package .venv site-packages so ultralytics/torch/cv2 are importable by ROS 2
_yolov11_venv_site="${_yolov11_pkg_dir}/.venv/lib/python3.12/site-packages"
if [[ -d "${_yolov11_venv_site}" ]] && [[ ":${PYTHONPATH:-}:" != *":${_yolov11_venv_site}:"* ]]; then
    export PYTHONPATH="${_yolov11_venv_site}:${PYTHONPATH:-}"
fi
if [[ -d "/home/amir/Downloads/librealsense/build/Release" ]] && \
   [[ ":${PYTHONPATH:-}:" != *":/home/amir/Downloads/librealsense/build/Release:"* ]]; then
    export PYTHONPATH="${PYTHONPATH:-}:/home/amir/Downloads/librealsense/build/Release"
fi

_yolov11_is_sourced() {
    [[ "${BASH_SOURCE[0]}" != "${0}" ]]
}

_yolov11_return_or_exit() {
    local code="$1"

    if _yolov11_is_sourced; then
        return "${code}"
    fi

    exit "${code}"
}

_yolov11_usage() {
    printf '%s\n' "Usage:"
    printf '%s\n' "  source scripts/launch.bash"
    printf '%s\n' "  scripts/launch.bash [start|carter|help]"
    printf '%s\n' "  WAREHOUSE_USD=/Isaac/Environments/Simple_Warehouse/warehouse_with_forklifts.usd scripts/launch.bash start"
    printf '%s\n' ""
    printf '%s\n' "Available NVIDIA warehouse stages (resolved via Isaac Sim asset root):"
    printf '%s\n' "  /Isaac/Samples/ROS2/Scenario/carter_warehouse_navigation.usd   (default, includes Nova Carter ROS 2 cameras)"
    printf '%s\n' "  /Isaac/Environments/Simple_Warehouse/warehouse_with_forklifts.usd"
    printf '%s\n' "  /Isaac/Environments/Simple_Warehouse/warehouse.usd"
}

_yolov11_start_isaac_sim() {
    local open_stage_script="${_yolov11_script_dir}/open_warehouse_stage.py"

    if [[ ! -e "${ISAACSIM}" ]]; then
        printf '%s\n' "ERROR: ISAACSIM does not exist: ${ISAACSIM}"
        printf '%s\n' "Override ISAACSIM_PATH if installed elsewhere."
        return 1
    fi

    if [[ ! -f "${open_stage_script}" ]]; then
        printf '%s\n' "ERROR: open-stage helper not found: ${open_stage_script}"
        return 1
    fi

    local win_script="${open_stage_script}"
    local win_isaac="${ISAACSIM}"
    if command -v wslpath >/dev/null 2>&1; then
        win_script="$(wslpath -w "${open_stage_script}")"
        win_isaac="$(wslpath -w "${ISAACSIM}")"
    fi

    printf '%s\n' "Starting Isaac Sim: ${ISAACSIM}"
    printf '%s\n' "Opening warehouse stage: ${WAREHOUSE_USD}"
    if command -v cmd.exe >/dev/null 2>&1; then
        cmd.exe /c "\"${win_isaac}\" --exec \"${win_script}\""
    else
        "${ISAACSIM}" --exec "${win_script}"
    fi
}

_yolov11_start_carter_stereo() {
    local carter_script="${ISAACSIM_PATH}/standalone_examples/api/isaacsim.ros2.bridge/carter_stereo.py"

    if [[ ! -e "${ISAACSIM_PYTHON}" ]]; then
        printf '%s\n' "ERROR: ISAACSIM_PYTHON does not exist: ${ISAACSIM_PYTHON}"
        return 1
    fi

    if [[ ! -f "${carter_script}" ]]; then
        printf '%s\n' "ERROR: Carter stereo example not found: ${carter_script}"
        return 1
    fi

    local win_script="${carter_script}"
    local win_py="${ISAACSIM_PYTHON}"
    if command -v wslpath >/dev/null 2>&1; then
        win_script="$(wslpath -w "${carter_script}")"
        win_py="$(wslpath -w "${ISAACSIM_PYTHON}")"
    fi

    printf '%s\n' "Starting Carter Warehouse ROS 2 stereo demo: ${carter_script}"
    printf '%s\n' "Camera topics: /front_stereo_camera/left/image_raw & /front_stereo_camera/left/camera_info"
    if command -v cmd.exe >/dev/null 2>&1; then
        cmd.exe /c "\"${win_py}\" \"${win_script}\""
    else
        "${ISAACSIM_PYTHON}" "${win_script}"
    fi
}

if _yolov11_is_sourced; then
    printf '%s\n' "ROS 2 (${ROS_DISTRO}), .venv PYTHONPATH, and Isaac Sim (${ISAACSIM_PATH}) environment configured."
    printf '%s\n' "Default WAREHOUSE_USD=${WAREHOUSE_USD}"
    printf '%s\n' "Run 'scripts/launch.bash carter' or 'scripts/launch.bash start' to launch Isaac Sim."
else
    case "${1:-start}" in
        start)
            _yolov11_start_isaac_sim
            _yolov11_return_or_exit "$?"
            ;;
        carter)
            _yolov11_start_carter_stereo
            _yolov11_return_or_exit "$?"
            ;;
        help|--help|-h)
            _yolov11_usage
            ;;
        *)
            printf '%s\n' "ERROR: unknown command: ${1}"
            _yolov11_usage
            _yolov11_return_or_exit 2
            ;;
    esac
fi
