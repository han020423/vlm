"""Jetson ROS 수신기와 기존 가상환경의 VLM 작업자를 실행한다.

기본 구성(11/09 정리): 질의 vlm_path, 박스 정보 objects, 물체 노드 켬(config/jetson_objects.yaml = A2, 사람 박스 통째로 빼기).
큰 VLM(4B) 상황 판단은 온도 확인 전이라 기본으로 끈다(situation_enable:=true로 켬). 값은 모두 실행 인자로 바꿀 수 있다.
2B 경로 질문(A1)은 11/12부터 기본으로 끈다(path_question:=on으로 켬). 막힘은 깊이 막힘 노드가 보고, 2B는 물체 분류만 묻는다.
  근거: 같은 993프레임에서 2B 처리 중앙 320→114 ms, 분류 1,341개 모두 같음(results/path_question_20261112).
2B 물체 분류는 11/13부터 추적 번호마다 기억한다(category_once:=on, 끄려면 off). 두 번 같으면 끝, 다르면 3번째로 다수결.
  근거: 같은 993프레임에서 질문 1,341→689, 프레임당 평균 160→80 ms, 번호 다수결과 같은 분류 91.6→95.3%.
"""
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from ament_index_python.packages import get_package_share_directory
from pathlib import Path

DEFAULTS = {'query_set': 'vlm_path', 'detections_source': 'objects', 'objects_enable': 'true', 'path_question': 'off',
            'category_once': 'on'}


def generate_launch_description():
    shared = Path(get_package_share_directory('vlm_bridge'))/'launch/vlm.launch.py'
    return LaunchDescription([DeclareLaunchArgument(name, default_value=value, description='Jetson 기본 구성(vlm.launch.py 설명 참고)')
                              for name, value in DEFAULTS.items()] + [
        IncludeLaunchDescription(PythonLaunchDescriptionSource(str(shared)),
            launch_arguments={'role': 'jetson', **{name: LaunchConfiguration(name) for name in DEFAULTS}}.items())])
