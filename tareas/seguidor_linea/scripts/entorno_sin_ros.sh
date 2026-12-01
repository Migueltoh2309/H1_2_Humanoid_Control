# source scripts/entorno_sin_ros.sh: el venv, el SDK de Unitree y el simulador de h1_2_sim2real,
# SIN ROS 2 (no se carga /opt/ros). Es lo que hace falta para sim/robot_sim.py y seguidor.py --sim.
_SEG="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
_S2R="$(cd "$_SEG/../.." && pwd)/h1_2_sim2real"
[ -d "$_S2R" ] || _S2R="$HOME/humanoid_ws/src/h1_2_sim2real"
[ -f "$HOME/venvs/h12/bin/activate" ] && source "$HOME/venvs/h12/bin/activate"
export H12_S2R="$_S2R"
export H12_S2R_COMUN="$_S2R/comun"
export PYTHONPATH="$_S2R/terceros/pydeps:$_S2R/terceros/unitree_sdk2_python:$_S2R/src/h1_2_sim2real"
export PYTHONNOUSERSITE=1
export MUJOCO_GL=egl
unset CYCLONEDDS_URI RMW_IMPLEMENTATION ROS_DISTRO AMENT_PREFIX_PATH
# la GPU NVIDIA para el render offscreen (EGL) y el visor
export __NV_PRIME_RENDER_OFFLOAD=1 __GLX_VENDOR_LIBRARY_NAME=nvidia
