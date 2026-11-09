"""Jetson ROS 수신기와 기존 가상환경의 VLM 작업자를 실행한다.

기본 구성(11/09 정리): 질의 vlm_path, 박스 정보 objects, 물체 노드 켬(config/jetson_objects.yaml = A2, 사람 박스 통째로 빼기).
큰 VLM(4B) 상황 판단은 온도 확인 전이라 기본으로 끈다(situation_enable:=true로 켬). 값은 모두 실행 인자로 바꿀 수 있다.
"""
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from ament_index_python.packages import get_package_share_directory
from pathlib import Path

DEFAULTS = {'query_set': 'vlm_path', 'detections_source': 'objects', 'objects_enable': 'true'}


def generate_launch_description():
    shared = Path(get_package_share_directory('vlm_bridge'))/'launch/vlm.launch.py'
    return LaunchDescription([DeclareLaunchArgument(name, default_value=value, description='Jetson 기본 구성(vlm.launch.py 설명 참고)')
                              for name, value in DEFAULTS.items()] + [
        IncludeLaunchDescription(PythonLaunchDescriptionSource(str(shared)),
            launch_arguments={'role': 'jetson', **{name: LaunchConfiguration(name) for name in DEFAULTS}}.items())])
