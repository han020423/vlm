"""IPC의 Gemini 335L을 여는 유일한 카메라 드라이버를 VLM과 같은 ROS 환경으로 실행한다."""
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from ament_index_python.packages import get_package_share_directory
from pathlib import Path


def generate_launch_description():
    shared = Path(get_package_share_directory('vlm_bridge'))/'launch/vlm.launch.py'
    return LaunchDescription([
        DeclareLaunchArgument('camera_rotation', default_value='180',
                              description='카메라 장착 방향. 180(뒤집어 단 카메라) / 0(바로 단 카메라)'),
        IncludeLaunchDescription(PythonLaunchDescriptionSource(str(shared)),
            launch_arguments={'role': 'camera', 'camera_rotation': LaunchConfiguration('camera_rotation')}.items())])
