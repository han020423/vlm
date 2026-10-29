# ROS 2 Jazzy 직접 설치 및 WSL–Jetson 유선 토픽 검증

2026-10-16 최종 구성은 **Jetson 호스트의 `/opt/ros/jazzy`에 apt로 직접 설치한 ROS 2 Jazzy ROS Base**다. 앞서 설치했던 ROS Docker 이미지와 `scripts/run_ros2_jetson.sh` Docker 실행기는 제거했다. 기존 Docker 엔진과 다른 프로젝트 자원은 제거하지 않았다.

## 설치 구성

| 항목 | 최종 구성 |
| --- | --- |
| Jetson | Orin NX 16GB / Ubuntu 24.04.4 / ARM64 |
| Jetson 유선 | `enP8p1s0`, `192.168.0.26/24` |
| IPC 대역 | PC의 WSL2 `Ubuntu-24.04`, 기존 ROS 2 Jazzy |
| PC 유선 / WSL mirrored | `192.168.0.15/24`, 물리 이더넷 1Gbps |
| Jetson ROS | `/opt/ros/jazzy`, `ros-jazzy-ros-base` apt 패키지 |
| ROS 도메인 / RMW | `61` / `rmw_fastrtps_cpp` |
| 전송 / 검색 | 유선 IP로 제한한 UDPv4 / 명시적 상대 IP |
| 시험 QoS | Reliable / Keep Last 1 / Volatile |

Jetson에서 `ROS_DISTRO=jazzy`, `/opt/ros/jazzy/bin/ros2`, 시스템 Python의 `rclpy` import를 확인했다. ROS CLI와 노드는 `/usr/bin/python3`로, VLM은 기존 `.venv-edgellm/bin/python`으로 실행한다. `.bashrc`에는 ROS 자동 source를 추가하지 않았다. ROS 환경은 ROS용 터미널에서만 불러온다.

설치 스크립트는 [install_ros2_jazzy_native.sh](../scripts/install_ros2_jazzy_native.sh)다. apt 전체 업그레이드·패키지 삭제·pip 설치를 실행하지 않는다. 먼저 apt 변경 계획을 검사해 아래 5개 패키지의 동일 upstream 버전 내 Ubuntu 패치 업데이트만 허용했다. CUDA·NVIDIA·TensorRT 패키지를 바꾸는 계획은 거절하도록 구성했다.

| 기존 시스템 패키지 | 설치 전 | 설치 후 |
| --- | --- | --- |
| libxml2 / libxml2-dev | `2.9.14+dfsg-1.3ubuntu3.7` | `2.9.14+dfsg-1.3ubuntu3.10` |
| libssl3t64 / openssl | `3.0.13-0ubuntu3.9` | `3.0.13-0ubuntu3.16` |
| libsqlite3-0 | `3.45.1-1ubuntu2.5` | `3.45.1-1ubuntu2.8` |

ROS 저장소·ROS Base와 의존성으로 시스템 패키지 274개를 새로 설치했다. 시스템 Python 배포판 24개가 추가로 보이지만, 기존 VLM에서 확인된 Python 패키지 133개의 버전은 유지됐다. 실제 사용되는 NumPy `2.2.6`, Pillow `10.2.0`, TensorRT `10.16.2.10`, packaging `24.0`도 동일하다. CUDA·NVIDIA·TensorRT·cuDNN 시스템 패키지와 기존 VLM 소스·실행 스크립트 해시는 유지됐다.

## 직접 설치 후 통신 재검증

| 요청 방향 | 데이터 | 성공 | 평균 응답 왕복 | 최대 응답 왕복 |
| --- | --- | --- | --- | --- |
| WSL → Jetson 호스트 | 문자열 | 30/30 | 1.350ms | 2.307ms |
| WSL → Jetson 호스트 | PNG | 10/10 | 6.311ms | 7.371ms |
| Jetson 호스트 → WSL | 문자열 | 30/30 | 1.271ms | 2.246ms |
| Jetson 호스트 → WSL | PNG | 10/10 | 8.879ms | 9.556ms |

PNG는 기존 확정 이미지에서 만든 512×288, 202,856바이트 파일이다. `sensor_msgs/CompressedImage`로 전송하고 수신 측이 SHA-256·요청 번호·바이트 수를 `std_msgs/String`으로 응답했다. 양방향 이미지 20건의 해시가 모두 일치했다. Jetson 노드는 컨테이너가 아닌 호스트명 `hana`에서 실행됐다.

측정은 송신 측 단조 시계로 요청 전송부터 응답 수신까지 계산했다. 응답은 전체 이미지를 재전송하는 대신 해시와 식별 정보를 돌려준다. 이미지 인코딩·디코딩·VLM은 이 시간에 포함되지 않는다. 소규모 단건 Reliable 시험이며 연속 입력·장시간 안정성·전체 1초 성능 검증은 다음 단계다.

시험 토픽은 `/vlm_link_test/<run-id>/request`, `/image`, `/reply`다. WSL과 Jetson의 시험 노드는 제한 시간 후 종료되며 상시 노드나 자동 시작 서비스를 설치하지 않았다.

## 기존 VLM 실행 확인

```bash
cd /home/hana/Desktop/vlm
bash scripts/run_video_fast.sh --headless --duration 5 \
  --output-dir .cache/ros2_native/vlm_after
```

직접 설치 후 기존 Qwen3-VL-2B AWQ / `path512_v2` 영상 추론 **10건 성공, 실패 0건, 추론 프로세스 종료 코드 0**을 확인했다. 전처리·질문·출력 보정을 바꾸지 않았다. 프레임→출력 1초 초과 표본이 있어 전체 지연 목표 달성으로 보고하지 않는다. ROS 수신 이미지를 VLM에 연결한 시험은 아직 아니다.

## 실행 방법

일반 ROS 명령은 Jetson 터미널에서 다음처럼 사용할 수 있다.

```bash
source /opt/ros/jazzy/setup.bash
ros2 --help
```

두 장비 통신 시험은 Jetson 터미널에서 응답 노드를 먼저 실행한다. Docker나 sudo가 필요하지 않다.

```bash
cd /home/hana/Desktop/vlm
export VLM_ROS_PEER=192.168.0.15
source scripts/ros2_link_env.sh
/usr/bin/python3 tools/ros2_link_probe.py responder \
  --run-id manual02 --timeout 120 \
  --output .cache/ros2_native/manual_jetson.json
```

PC의 WSL `Ubuntu-24.04` 터미널에서 실행한다.

```bash
cd /mnt/c/Users/RND-001/prj/vlm
export VLM_ROS_PEER=192.168.0.26
source scripts/ros2_link_env.sh
/usr/bin/python3 tools/ros2_link_probe.py probe --run-id manual02 \
  --image .cache/ros2_link/probe.png \
  --output .cache/ros2_native/manual_wsl.json
```

반대 방향은 WSL에서 responder, Jetson에서 probe를 실행한다. 두 장비의 run-id를 맞춘다. [네트워크 설정](../scripts/ros2_link_env.sh)과 [시험기](../tools/ros2_link_probe.py)를 공통으로 사용한다.

## WSL 네트워크와 방화벽

앞서 설정한 mirrored 모드와 좁은 범위의 방화벽 규칙을 그대로 사용한다. `C:\Users\RND-001\.wslconfig`에는 다음 설정이 있다.

```ini
[wsl2]
networkingMode=mirrored
firewall=true
```

Windows Defender·Hyper-V의 `VLM-ROS2-Jazzy-D61-Jetson` 규칙은 Jetson IP `192.168.0.26`에서 domain 61의 UDP `22650–22859`로 오는 트래픽만 허용한다. Windows 규칙은 유선 어댑터로도 제한한다. 현재 주소는 DHCP 주소이며 고정 IP 설정은 변경하지 않았다. 주소가 바뀌면 피어 설정과 해당 방화벽 규칙을 조정한다.

## 증빙

- [최종 직접 설치 측정 요약](../results/ros2_native_20261016/summary.json)
- [WSL 요청·Jetson 응답](../results/ros2_native_20261016/wsl_probe.json), [Jetson 요청·WSL 응답](../results/ros2_native_20261016/jetson_probe.json)
- [VLM·시스템 패키지 비교](../results/ros2_native_20261016/protected_after.json), [실제 사용 의존성 버전 확인](../results/ros2_native_20261016/dependency_verification.json)
- [VLM 추론 세션](../results/ros2_native_20261016/vlm_after/session.json), [실제 10건 응답](../results/ros2_native_20261016/vlm_after/responses.jsonl)
- [직접 설치 로그와 Docker 제거 기록](../results/ros2_native_20261016/native_install.log), [최종 설치·제거 상태 확인](../results/ros2_native_20261016/native_final_install_check.log)

앞선 Docker 시험 증빙은 `results/ros2_ethernet_20261016`에 과거 기록으로 남아 있다. 현재 실행 구성은 위의 호스트 직접 설치 방식이다.
