#!/bin/bash
# YOLO26-seg detection + upright 3D boxes on a workstation, from a Looper bag or a live Looper.
# Runs on the host, unlike the other run_*.sh: the nodes go in the tinynav image (GPU), while the bag
# and RViz stay on the host, whose ROS reads MCAP bags (the image cannot).
#
#   bash scripts/run_object_detection.sh [BAG]    # without BAG: live Looper topics on ROS_DOMAIN_ID
#
# Env: MOUNT_PITCH  camera pitch below level, deg (default 0; ~15 for the handheld 1021 bag)
#      ROS_DOMAIN_ID (default 0)   IMAGE  the tinynav image (default tinynav:latest)
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
SESSION_NAME="tinynav_object_detection"
BAG="${1:-}"
MOUNT_PITCH="${MOUNT_PITCH:-0}"
DOMAIN="${ROS_DOMAIN_ID:-0}"
IMAGE="${IMAGE:-tinynav:latest}"
ENGINE="tinynav/models/yolo26s_seg_dynamic_$(uname -m).plan"

if [[ ! -f "$ROOT_DIR/$ENGINE" ]]; then
  echo "Missing $ENGINE. Build it once with:"
  echo "  docker run --rm --gpus all --user \$(id -u):\$(id -g) -v $ROOT_DIR/tinynav/models:/m -w /m --entrypoint bash $IMAGE -c 'make yolo26s_seg TRTEXEC=/usr/src/tensorrt/bin/trtexec'"
  exit 1
fi
if [[ -n "$BAG" && ! -e "$BAG" ]]; then
  echo "No such bag: $BAG"
  exit 1
fi

# The container runs as root and the host as you, so Fast-DDS shared memory cannot connect them:
# discovery works but no data arrives. Both sides use UDP.
ros_env="source /opt/ros/humble/setup.bash && export ROS_DOMAIN_ID=$DOMAIN RMW_IMPLEMENTATION=rmw_fastrtps_cpp FASTDDS_BUILTIN_TRANSPORTS=UDPv4"

# In the container: the Looper bridge (-> /slam/depth, /slam/camera_info and the world -> camera TF that
# docs/vis.rviz is drawn in), the 3D box node and the 2D node.
# --init, no TTY: docker forwards Ctrl-C and the hang-up of a closed tmux session to the 2D node, whose
# exit stops the container and everything in it.
nodes="source /opt/ros/humble/setup.bash
export PYTHONPATH=/tinynav-src:\$PYTHONPATH PYTHONDONTWRITEBYTECODE=1
cd /tinynav-src
python3 tool/looper_bridge_node.py > /tmp/looper_bridge.log 2>&1 &
python3 -m tinynav.core.object_box3d_node --mount_pitch $MOUNT_PITCH &
exec python3 -m tinynav.core.object_detection_node --engine /tinynav-src/$ENGINE"
printf -v nodes_cmd '%q ' docker run --rm --init --name "$SESSION_NAME" --gpus all --net host --ipc host \
  -e ROS_DOMAIN_ID="$DOMAIN" -e RMW_IMPLEMENTATION=rmw_fastrtps_cpp -e FASTDDS_BUILTIN_TRANSPORTS=UDPv4 \
  -v "$ROOT_DIR:/tinynav-src" --entrypoint bash "$IMAGE" -c "$nodes"

if [[ -n "$BAG" ]]; then
  printf -v bag_q '%q' "$(realpath "$BAG")"
  bag_cmd="$ros_env && sleep 10 && ros2 bag play --loop $bag_q"  # sleep: the 2D node loads its engine first
else
  bag_cmd="$ros_env && echo 'No bag given: expecting live Looper topics on ROS_DOMAIN_ID=$DOMAIN.' && ros2 topic list"
fi
rviz_cmd="$ros_env && rviz2 -d $ROOT_DIR/docs/vis.rviz"

tmux kill-session -t "$SESSION_NAME" >/dev/null 2>&1 || true
docker rm -f "$SESSION_NAME" >/dev/null 2>&1 || true
tmux new-session -d -s "$SESSION_NAME" \; \
  split-window -v \; \
  split-window -h \; \
  select-pane -t 0 \; send-keys "$nodes_cmd" C-m \; \
  select-pane -t 1 \; send-keys "$bag_cmd" C-m \; \
  select-pane -t 2 \; send-keys "$rviz_cmd" C-m \; \
  select-pane -t 0
if [[ -t 1 ]]; then
  tmux attach -t "$SESSION_NAME"
else
  echo "Started tmux session $SESSION_NAME; attach with: tmux attach -t $SESSION_NAME"
fi
