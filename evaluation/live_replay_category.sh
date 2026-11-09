#!/usr/bin/env bash
# Jetson ROS 시험: 실제 jetson_objects + jetson_vlm(vlm_path)에 기록을 실시간으로 흘린다. domain 77, 카메라 없음.
cd ~/Desktop/vlm
export VLM_PROJECT_ROOT=$PWD VLM_ROS_PEER=127.0.0.1 VLM_ROS_DOMAIN_ID=77
source scripts/ros2_link_env.sh > /dev/null
R=results/vlm_live_category_20261105
S=data/laptop_live_20261104/amr
mkdir -p $R
GALLERY="-p gallery_photos:=$PWD/data/sam_dino_test_20261102/photo_boxes.json -p gallery_dir:=$PWD/data/sam_dino_test_20261102/photos"
tegrastats --interval 1000 --logfile $R/tegrastats.log &
TEGRA=$!
/usr/bin/python3 scripts/jetson_objects.py --ros-args --params-file config/jetson_objects.yaml $GALLERY > $R/objects.log 2>&1 &
OBJ=$!
/usr/bin/python3 scripts/jetson_vlm.py --config config/ipc_vlm.json --duration 150 --output-dir $R/vlm --query-set vlm_path --detections-source objects > $R/vlm.log 2>&1 &
VLM=$!
for i in $(seq 1 120); do grep -q "준비\|ready\|READY" $R/vlm.log 2>/dev/null && break; sleep 1; done
sleep 15
/usr/bin/python3 evaluation/replay_vlm_live.py --session $S --seconds 90 --fps 5 --noise --out $R/replay.json > $R/replay.log 2>&1
kill -INT $VLM 2>/dev/null
wait $VLM
kill -INT $OBJ
wait $OBJ
kill $TEGRA
echo "done $(date +%T)"
