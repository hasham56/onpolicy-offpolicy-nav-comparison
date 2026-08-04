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
roslaunch onpolicy_offpolicy_nav_comparison generate_world.launch
source src/onpolicy_offpolicy_nav_comparison/worlds/spawn_config.env

# Launch Gazebo in background so we can start the fire oscillator once it's ready
roslaunch onpolicy_offpolicy_nav_comparison main.launch > ~/demo_gazebo.log 2>&1 &
LAUNCH_PID=$!

cleanup() {
    echo ""
    echo "[demo] Shutting down..."
    kill "$LAUNCH_PID" 2>/dev/null
    wait "$LAUNCH_PID" 2>/dev/null
    exit 0
}
trap cleanup INT TERM

# Wait for Gazebo (up to 60 s)
echo "[demo] Waiting for Gazebo..."
ELAPSED=0
until rosservice info /gazebo/set_model_state > /dev/null 2>&1; do
    sleep 2
    ELAPSED=$((ELAPSED + 2))
    if [ "$ELAPSED" -ge 60 ]; then
        echo "[demo] ERROR: Gazebo not ready after 60s — see ~/demo_gazebo.log"
        cleanup
    fi
done
echo "[demo] Gazebo ready (${ELAPSED}s)"

# Start fire oscillator in background
python3 src/onpolicy_offpolicy_nav_comparison/scripts/fire_oscillator.py &
OSC_PID=$!
echo "[demo] Fire oscillator started (PID $OSC_PID)"

echo ""
echo "  ================================================"
echo "  In a SECOND terminal run:"
echo "    python3 src/onpolicy_offpolicy_nav_comparison/scripts/demo.py --ppo   # or --sac"
echo "  Re-run that command as many times as you like."
echo "  Press Ctrl-C HERE to shut down everything."
echo "  ================================================"
echo ""

# Keep running until Ctrl-C (wait on the roslaunch process)
wait "$LAUNCH_PID"
cleanup
