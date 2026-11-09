#!/usr/bin/env bash
# Jetson ROS 부하 시험: 실제 jetson_objects + jetson_vlm(2B, vlm_path) [+ jetson_situation(4B, 3초)]에 11/04 기록을 5fps로 흘린다.
# domain 77, 카메라·IPC 없음. 사용: bash evaluation/live_replay_situation.sh <결과 폴더> <with4b: 1|0> [재생 초]
cd ~/Desktop/vlm
export VLM_PROJECT_ROOT=$PWD VLM_ROS_PEER=127.0.0.1 VLM_ROS_DOMAIN_ID=77
source scripts/ros2_link_env.sh > /dev/null
R=$1
WITH4B=$2
SECONDS_REPLAY=${3:-300}
S=data/laptop_live_20261104/amr
mkdir -p $R
GALLERY="-p gallery_photos:=$PWD/data/sam_dino_test_20261102/photo_boxes.json -p gallery_dir:=$PWD/data/sam_dino_test_20261102/photos"
tegrastats --interval 1000 --logfile $R/tegrastats.log &
TEGRA=$!
/usr/bin/python3 scripts/jetson_objects.py --ros-args --params-file config/jetson_objects.yaml $GALLERY > $R/objects.log 2>&1 &
OBJ=$!
/usr/bin/python3 scripts/jetson_vlm.py --config config/ipc_vlm.json --output-dir $R/vlm --query-set vlm_path --detections-source objects > $R/vlm.log 2>&1 &
VLM=$!
SIT=
if [ "$WITH4B" = 1 ]; then
    /usr/bin/python3 scripts/jetson_situation.py --config config/ipc_vlm.json --output-dir $R/situation > $R/situation.log 2>&1 &
    SIT=$!
fi
for i in $(seq 1 300); do
    grep -q "MODEL_READY" $R/vlm.log 2>/dev/null && { [ -z "$SIT" ] || grep -q "SITUATION_READY" $R/situation.log 2>/dev/null; } && break
    sleep 1
done
echo "ready $(date +%T)" > $R/ready.txt
sleep 15
/usr/bin/python3 evaluation/replay_vlm_live.py --session $S --seconds $SECONDS_REPLAY --fps 5 --noise --out $R/replay.json > $R/replay.log 2>&1
for p in $SIT $VLM $OBJ; do kill -INT $p 2>/dev/null; done
for p in $SIT $VLM $OBJ; do wait $p; done
kill $TEGRA
echo "done $(date +%T)" >> $R/ready.txt
