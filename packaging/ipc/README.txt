Gemini 335L → Ubuntu IPC → Jetson VLM
간단 이식 가이드 | 2026-10-21

구조
  IPC: 카메라 수집, ROS 송수신, 화면 표시
  Jetson: 기존 Qwen3-VL-2B / path512_v2 추론 (출력 모드 3가지 선택)
  이 묶음은 IPC용이다. Jetson의 모델과 가상환경은 기존 것을 사용한다.
  amr_detection(객체 인식)과 같이 쓸 때는 4-2의 카메라 공유 방식으로 실행한다.

준비물
  Ubuntu 24.04 64비트 IPC(amd64 또는 arm64), 설치 중 인터넷/관리자 권한
  Gemini 335L + USB 3.x 연결, IPC↔Jetson Ethernet 연결
  현재와 같은 GUI를 쓰려면 Ubuntu 데스크톱 세션이 필요하다.
  화면 없는 IPC는 아래 headless 명령으로 실행한다.

1. IPC에 압축 풀기
  압축 파일을 IPC의 다운로드 폴더에 복사하고 터미널에서 실행:

    cd ~/Downloads
    tar -xzf ipc_vlm_ubuntu24.04.tar.gz -C ~
    cd ~/vlm

  압축 안의 최상위 폴더는 vlm이다.
  기존 ~/vlm이 있다면 그 위에 덮어 풀지 말고 다른 폴더에 풀어 사용한다.

2. IPC 설치 — 최초 한 번
  아래 IP는 Jetson 주소다. Jetson 주소가 다르면 바꿔 입력한다.

    bash setup_ipc.sh 192.168.0.26

  설치 파일이 ROS 2 Jazzy·필요 라이브러리·Orbbec 카메라 드라이버 설치, ROS 빌드,
  카메라 video 그룹·USB 권한, 터미널 환경 등록을 진행한다.
  이미 설치된 ROS Jazzy는 사용하고 필요한 의존성 설치를 확인한다.
  전체 OS 업그레이드나 Jetson 접속·수정은 하지 않는다.
  카메라 권한 추가 안내가 나오면 로그아웃 후 다시 로그인한다.
  정상 완료 후 새 터미널에서는 source/IP/domain 입력을 반복할 필요 없다.
  이 터미널의 ROS 기본 domain은 설정 파일에 맞춰 61이 된다.

2-1. (압축 파일 대신) GitHub 저장소에서 설치·갱신
  저장소가 비공개이므로 해당 PC에서 GitHub 로그인(gh auth login 또는 SSH 키)이 먼저 필요하다.

    git clone https://github.com/han020423/vlm.git ~/vlm_git
    cd ~/vlm_git
    bash packaging/ipc/setup_ipc.sh 192.168.0.26

  갱신(이미 설치한 PC, 패키지 설치 생략):

    cd ~/vlm_git && git pull
    bash packaging/ipc/setup_ipc.sh 192.168.0.26 --skip-packages

  저장소 루트가 패키지 폴더가 되고 터미널 환경은 packaging/ipc/scripts/ipc_env.bash로 등록된다.
  ROS 통신(DDS)은 기본 Fast DDS다. CycloneDDS로 바꾸려면 터미널 환경을 읽기 전에 export VLM_RMW=cyclonedds
  (launch도 이 값을 따른다. 한 번만이면 rmw:=cyclonedds). 카메라·amr·VLM·Jetson이 모두 같아야 한다.
  Fast DDS 주소 제한은 IPC에서 기본으로 걸지 않는다(11/25). 예전처럼 걸려면 터미널 환경을 읽기 전에
  export VLM_DDS_WHITELIST=true (launch 한 번만이면 dds_whitelist:=true). Jetson은 늘 건다.
  모델·데이터 이미지는 저장소에 없지만 IPC 실행에는 필요 없다.

3. 카메라와 IP 맞추기
  카메라는 PC에서 분리하여 IPC의 USB 3.x 포트에 직접 꽂는다.
  실제 Ubuntu IPC에는 WSL/usbipd가 필요 없다.
  IPC와 Jetson이 서로 통신할 수 있는 IP를 사용한다.

    hostname -I
    ping -c 3 192.168.0.26
    lsusb

  hostname -I에서 Jetson과 연결된 Ethernet의 IPC 주소를 확인한다.
  Jetson에서 아래 파일을 연다:

    nano /home/hana/Desktop/vlm/config/ipc_vlm.json

  network.jetson_peer의 기존 PC 주소 192.168.0.10을 새 IPC 주소로 바꾼다.
  예: IPC 주소가 192.168.0.30이면 "jetson_peer": "192.168.0.30"
  양쪽 domain_id=61, topic_prefix="/vlm_live"는 동일하게 유지한다.
  설정 변경 후 Jetson 프로그램은 다시 실행한다. 코드 재빌드는 필요 없다.
  Jetson에서 setup_ipc.sh를 실행하거나 이 묶음을 기존 모델 폴더에 덮어쓰지 않는다.

4. 실행
  먼저 Jetson 터미널:

    cd /home/hana/Desktop/vlm
    source /opt/ros/jazzy/setup.bash
    source ros2_install/setup.bash
    ros2 launch vlm_bridge jetson.launch.py

  MODEL_READY가 나오면 추론 준비 완료다.

  Jetson 출력 모드는 실행할 때 고른다. 바꾸려면 Jetson만 끄고 다시 실행한다.

    ros2 launch vlm_bridge jetson.launch.py                               # 기본: 경로 + 물체 카테고리, 물체 노드(A2) 켬
    ros2 launch vlm_bridge jetson.launch.py situation_enable:=true        # + 큰 VLM(4B) 상황 판단, 이상이면 이벤트

  예전 세 상태 질문은 아래 인자를 붙인다.

    OLD="query_set:=path512_v2 detections_source:=detections objects_enable:=false"
    ros2 launch vlm_bridge jetson.launch.py $OLD                          # 세 상태
    ros2 launch vlm_bridge jetson.launch.py $OLD output_mode:=sentence    # 영어 문장 설명
    ros2 launch vlm_bridge jetson.launch.py $OLD output_mode:=append_summary   # 세 상태 + summary

  IPC 명령은 모드와 관계없이 같다. 화면은 Jetson 결과에 맞춰 바뀐다.

4-1. VLM만 실행 (IPC가 카메라를 직접 연다)
  ipc.launch.py 기본값은 4-2(amr_detection과 카메라 공유)라서 VLM만 쓸 때는 인자를 붙인다.
  IPC의 새 터미널 — 화면 표시:

    ros2 launch vlm_bridge ipc.launch.py camera_source:=v4l2 depth_enable:=false detections_enable:=false

  또는 화면 없이 실행(같은 인자에 headless:=true 추가):

    ros2 launch vlm_bridge ipc.launch.py camera_source:=v4l2 depth_enable:=false detections_enable:=false headless:=true

  두 IPC 명령 중 하나만 실행한다. 종료는 각각의 터미널에서 Ctrl+C.
  화면 없이 실행해도 카메라 수집·영상 전송·결과 수신·로그 저장은 계속된다.
  setup_ipc.sh는 설치용이고, 평소 프로그램 실행은 ros2 launch로 한다.

4-2. amr_detection과 함께 실행 (카메라 공유)
  카메라는 드라이버 하나만 열고, VLM과 amr_detection은 그 토픽을 함께 받는다.
  4-1 방식이나 amr의 start_camera:=true와 동시에 쓰지 않는다.
  IPC 새 터미널 3개에서 이 순서로 실행한다:

    ros2 launch vlm_bridge camera.launch.py
    ros2 launch amr_vision vision.launch.py
    ros2 launch vlm_bridge ipc.launch.py

  (셋째 줄 기본값 = camera_source ros, 깊이·amr 박스 전송 켬. 11/13부터)
  막힘 이벤트는 기본으로 제어의 정지 완료 신호로 시작한다(11/25). 정지 신호가 없는 곳(노트북·리프트형·재생 시험)은
  셋째 줄에 block_trigger:=path_block을 붙인다(또는 export VLM_BLOCK_TRIGGER=path_block).

  첫 줄: 카메라 드라이버. 로그에 Initialize device cost가 나오면 준비 완료.
  둘째 줄: amr_detection. start_camera는 붙이지 않는다. 그 터미널에서
    amr 작업공간 setup.bash를 먼저 source 한다. domain은 61로 같아야 한다.
  셋째 줄: VLM. 화면 아래에 RGB 640×480이 표시된다.
  카메라 해상도는 640×480 30fps(컬러·깊이)이며 launch/vlm.launch.py의 CAMERA_ARGS에서만 바꾼다.
  카메라는 AMR에 180° 뒤집어 달고, 드라이버가 영상·깊이를 180° 돌려 정방향으로 발행한다
  (CAMERA_ARGS의 color_format RGB + color_rotation/depth_rotation 180). 카메라는 USB 3.x에 직접 연결한다.
  amr_detection은 image_rotation_deg 0으로 맞춘다. 장착 방향을 바꾸면 두 곳을 같이 바꾼다.
  종료는 VLM → amr → 카메라 순서로 Ctrl+C.
  카메라 종료 시 exit code 139가 나와도 Orbbec 공식 launch와 같은 증상이며 카메라는 정상 해제된다.

4-3. AMR 운영 질의 v1 (경로·바닥 위험·가까운 사람 위치)
  amr 탐지 박스를 VLM 질의에 쓴다. 4-2처럼 카메라·amr을 먼저 켠다.
  amr은 detections_enable:=true로 실행한다(/amr/vision/detections 발행).

    Jetson: ros2 launch vlm_bridge jetson.launch.py query_set:=vlm_amr_v1
    IPC:    ros2 launch vlm_bridge ipc.launch.py camera_source:=ros detections_enable:=true

  프레임마다 묻는 것:
    경로(A1): 기존 path512_v2 경로 질문 그대로 (열린 통로 / 차단 의심)
    바닥 위험물(C1): 통로 바닥에 액체·잔해·케이블·호스·떨어진 물건 (있음 / 없음 / 판단 불가)
    가까운 사람(B2): amr이 잡은 사람 중 가장 가까운 1명이 통로 안 / 옆 / 밖
      amr 결과에 사람이 없으면 "사람 없음", amr 결과를 못 받으면 "판단 안 함"으로 묻지 않는다.
  추론은 질문 2~3개로 프레임당 약 0.4~0.5초다. 사람·운반장비 상태는 이 모드에서 묻지 않는다.
  query_set을 안 주면 기존 세 상태(path512_v2)로 동작한다. output_mode·object_context와 같이 쓰지 않는다.

4-4. AMR 운영 질의 v2 (경로·경로 안 사람)
  amr이 /amr/vision/floor_plane(바닥 평면, detections_enable:=true일 때 발행)을 내야 한다.
  IPC가 이 토픽을 Jetson으로 중계하고, Jetson이 사진에 진행 통로(폭 1.5m × 앞 0.3~4m)를 초록으로 칠해 묻는다.

    Jetson: ros2 launch vlm_bridge jetson.launch.py query_set:=vlm_amr_v2
    IPC:    ros2 launch vlm_bridge ipc.launch.py camera_source:=ros detections_enable:=true

  프레임마다 묻는 것:
    경로(A1): 기존 path512_v2 경로 질문 그대로 (열린 통로 / 차단 의심)
    경로 안 사람(P): 초록 통로 안에 서 있는 사람이 있나 (있음 / 없음)
      바닥 평면을 5초 넘게 못 받으면 "판단 안 함 (amr 바닥 정보 미수신)"으로 묻지 않는다.
  IPC 화면에도 같은 바닥 평면으로 같은 초록 통로를 영상 위에 그린다("통로 표시" 줄에 바닥 출처·수신 경과).
  끄려면 config/ipc_vlm.json의 ipc에 "show_corridor": false를 넣는다.
  추론은 질문 2개로 프레임당 약 0.35~0.45초다. 바닥 위험물은 보류라 이 모드에 없다.

5. 수신 확인
  IPC에서 터미널을 하나 더 열고:

    ros2 topic list
    ros2 topic echo /vlm_live/result --field data

  토픽:
    /vlm_live/image/compressed : IPC → Jetson 이미지
    /vlm_live/result           : Jetson → IPC 추론 결과
    /vlm_live/status           : Jetson → IPC 동작 상태

  success=true: 추론 처리 완료. 판정 정확도를 보증하는 값은 아니다.
  states.people: 사람 / states.equipment: 운반장비 / states.path: 경로
  query_set vlm_amr_v1이면 schema_version 3이고 amr_queries에
    path(경로) / floor_hazard(yes·no·unknown) / person(status, answer: in_path·beside·away, 대상 id, 위치 문구)가 있다.
  query_set vlm_amr_v2이면 schema_version 3이고 amr_queries에
    path(경로) / person_in_path(status ok·unavailable, in_path: yes·no, floor_source)가 있다.
  query_set vlm_path이면 schema_version 3이고 amr_queries에 path(경로), objects_status, named(이름 없는 물체의 category·distance_m·bbox, category는 person·vehicle·item·structure)가 있다.
  사람·장비는 물체 결과를 쓴다.
  실행 기록은 ~/vlm/results/ipc_vlm 아래에 저장된다.
  현재 기능은 RGB 분석까지이며 깊이 영상과 AMR 주행 제어는 포함하지 않는다.

안 될 때
  ros2를 못 찾음: 그 터미널에서 source scripts/ipc_env.bash (~/.bashrc에는 넣지 않음, 아래 '파일과 환경').
  카메라 없음: lsusb와 ls /dev/video* 확인. USB 3.x 포트와 케이블 확인.
  카메라 권한: 설치 시 그룹을 추가했다면 로그아웃/로그인. 다른 앱의 카메라 점유 확인.
  결과 없음: 양쪽 실행, MODEL_READY, 상대 IP, domain 61, 방화벽 확인.
  result의 긴 내용이 ...으로 생략됨: 위처럼 --field data를 붙여 확인.
  화면을 열 수 없음: 데스크톱에서 실행하거나 headless:=true 사용.
  "이미 실행 중": 기존 IPC 프로그램을 종료한 후 다시 실행.
  카메라 공유 시 VLM 화면에 "카메라 토픽 수신 대기": camera.launch.py 실행 여부와 domain 확인.
  camera.launch.py가 장치를 못 엶: 다른 프로그램의 카메라 점유 확인 후
    rm -f /dev/shm/orbbec_device_lock 로 남은 잠금을 지우고 다시 실행.

  방화벽이 활성화되어 있다면 양쪽에서 상대 장비의 DDS UDP 통신을 허용한다.
  예: IPC의 UFW가 활성화되어 있고 Jetson IP가 192.168.0.26, domain 61일 때:

    sudo ufw allow from 192.168.0.26 to any port 22650:22899 proto udp

  방화벽 전체를 끄지 않는다. Jetson에도 제한이 있다면 새 IPC 주소를 허용한다.

파일과 환경
  scripts/ipc_vlm.py: 카메라·통신·화면을 합친 IPC 프로그램
  scripts/event_translator.py: 4B 영어 문장에 한국어(*_ko)를 붙이는 번역 노드(IPC launch에서 기본으로 뜸, 화면 4B 칸·이벤트·ACS 한국어, translate_ko:=false로 끔)
  models/quickmt_en_ko_ft2_20261119: 번역 모델. git에는 해시 기록만 있고 파일은 GitHub Release 첨부.
    setup_ipc.sh가 공개 저장소 han020423/hana-amr-ai Release models-20261230에서 받아 오고(curl),
    받지 못하면 .cache/ipc_setup에 복사해 둔 압축 파일을 확인해 설치한다.
  .pylib/translate: 번역용 파이썬 패키지(ctranslate2·sentencepiece). 시스템 파이썬과 따로 setup_ipc.sh가 설치
  scripts/jetson_vlm.py: ROS 패키지 빌드에 포함되는 기존 Jetson 진입점
  launch/: ros2 launch 실행 설정 (camera.launch.py: 공유용 카메라 드라이버)
  config/ipc_vlm.json: IP·카메라·전송 설정 (camera.source: v4l2 직접 열기 / ros 토픽 구독)
  scripts/ipc_env.bash: 실제 IPC의 터미널용 ROS 설정
  setup_ipc.sh: 최초 설치/재빌드
  MANIFEST.json: 파일 해시와 원본 정보

  모델·가상환경·과거 로그·WSL 빌드 결과·개인 인증 정보는 포함하지 않는다.
  WSL 전용 CLI 데몬 보정도 실제 IPC에는 적용하지 않는다.
  12/30부터 설치는 ~/.bashrc를 바꾸지 않는다. ipc_env.bash가 ROS 도메인·RMW·Fast DDS 설정을 터미널 전체에 걸어
  주행이 bash -ic로 켜지는 PC에서 주행 설정이 바뀌기 때문. AI 실행은 묶음 실행 또는 그 터미널에서만 source.
  예전처럼 넣으려면 setup_ipc.sh ... --write-bashrc(백업은 .cache/ipc_setup).
  소스를 수정하면 setup_ipc.sh로 재빌드하거나 안내된 colcon 방식으로 다시 빌드한다.
  실행 중인 프로그램을 끝내고 재빌드한 다음 다시 실행한다.

검증 범위
  실제 WSL 카메라↔Jetson 왕복 추론이 검증된 실행 소스를 묶었다.
  2026-10-21 WSL에서 카메라 공유 방식(카메라 드라이버 + amr_detection + VLM)을 60초 동시 실행했다.
  이식 묶음은 별도 폴더 압축 해제·빌드·설치 경로와 headless 실행을 검사한다.
  새 IPC의 신규 apt 설치와 카메라 드라이버·권한·방화벽은 현장에서 확인해야 한다.

ROS 공식 설치 절차:
  https://docs.ros.org/en/jazzy/Installation/Ubuntu-Install-Debs.html
  https://github.com/ros-infrastructure/ros-apt-source
