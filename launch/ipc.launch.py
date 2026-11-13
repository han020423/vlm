"""IPC 카메라·ROS 송수신·GUI를 함께 실행한다.

기본 구성(11/13, amr 코드 리뷰 반영): amr_detection과 카메라를 공유하는 운영 구성과 같게 둔다.
camera_source ros(카메라 드라이버 토픽을 받음), 깊이·amr 박스 전송 켬. 깊이 물체(objects_source)는 설정 ipc.objects_source(ipc).
VLM만 쓸 때(IPC가 카메라를 직접 엶)는 camera_source:=v4l2 depth_enable:=false detections_enable:=false. 값은 모두 실행 인자로 바꿀 수 있다.
"""
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from ament_index_python.packages import get_package_share_directory
from pathlib import Path

DEFAULTS = {'camera_source': 'ros', 'depth_enable': 'true', 'detections_enable': 'true'}


def generate_launch_description():
    shared = Path(get_package_share_directory('vlm_bridge'))/'launch/vlm.launch.py'
    return LaunchDescription([DeclareLaunchArgument(name, default_value=value, description='IPC 기본 구성(vlm.launch.py 설명 참고)')
                              for name, value in DEFAULTS.items()] + [
        IncludeLaunchDescription(PythonLaunchDescriptionSource(str(shared)),
            launch_arguments={'role': 'ipc', **{name: LaunchConfiguration(name) for name in DEFAULTS}}.items())])
