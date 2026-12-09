cmake_minimum_required(VERSION 3.16)
project(vlm_bridge NONE)
find_package(ament_cmake REQUIRED)

# 모델/가상환경은 복사하지 않고 장비의 기존 프로젝트를 참조한다.
# 다른 장비에서 소스 패키지를 빌드하면 그 장비의 경로로 다시 기록된다.
file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/project_root.txt" "${CMAKE_CURRENT_SOURCE_DIR}\n")
install(FILES "${CMAKE_CURRENT_BINARY_DIR}/project_root.txt" DESTINATION share/${PROJECT_NAME})
install(PROGRAMS scripts/ipc_vlm.py scripts/jetson_vlm.py scripts/jetson_objects.py scripts/jetson_situation.py scripts/jetson_thermal.py scripts/jetson_llm.py scripts/event_forwarder.py scripts/event_translator.py DESTINATION lib/${PROJECT_NAME})
install(DIRECTORY launch/ DESTINATION share/${PROJECT_NAME}/launch FILES_MATCHING PATTERN "*.launch.py")
install(FILES config/ipc_vlm.json DESTINATION share/${PROJECT_NAME}/config)
ament_package()
