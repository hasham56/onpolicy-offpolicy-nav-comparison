#!/bin/bash
export DISABLE_ROS1_EOL_WARNINGS=1
export ROS_MASTER_URI=http://localhost:11311
export ROS_IP=127.0.0.1
# Resolve the catkin workspace root from this script's own location — portable across machines
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WS_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
cd "$WS_ROOT"
catkin_make
# Make this workspace's packages discoverable to roslaunch (no manual sourcing needed)
[ -f "$WS_ROOT/devel/setup.bash" ] && source "$WS_ROOT/devel/setup.bash"
python3 src/onpolicy_offpolicy_nav_comparison/scripts/generate_world.py
source src/onpolicy_offpolicy_nav_comparison/worlds/spawn_config.env

# Launch Gazebo in background — redirects the spam (clock-reset WARNs, etc.) to a log file
echo "[run] Starting Gazebo (output → ~/gazebo_training.log) ..."
roslaunch onpolicy_offpolicy_nav_comparison main.launch > ~/gazebo_training.log 2>&1 &
LAUNCH_PID=$!

cleanup() {
    echo ""
    echo "[run] Shutting down Gazebo..."
    kill "$LAUNCH_PID" 2>/dev/null
    wait "$LAUNCH_PID" 2>/dev/null
    exit 0
}
trap cleanup INT TERM

# Wait for Gazebo to be ready (up to 60 s)
echo "[run] Waiting for Gazebo..."
ELAPSED=0
until rosservice info /gazebo/set_model_state > /dev/null 2>&1; do
    sleep 2
    ELAPSED=$((ELAPSED + 2))
    if [ "$ELAPSED" -ge 60 ]; then
        echo "[run] ERROR: Gazebo not ready after 60s — see ~/gazebo_training.log"
        cleanup
    fi
done
echo "[run] Gazebo ready (${ELAPSED}s)  |  Logs: ~/gazebo_training.log"
echo ""
echo "  ====================================================="
echo "  Run training in THIS terminal or a new one:"
echo "    python3 src/onpolicy_offpolicy_nav_comparison/scripts/hazard_train_ppo.py"
echo "    python3 src/onpolicy_offpolicy_nav_comparison/scripts/hazard_train_sac.py"
echo ""
echo "  Press Ctrl-C HERE to shut down Gazebo."
echo "  ====================================================="
echo ""

wait "$LAUNCH_PID"
cleanup
