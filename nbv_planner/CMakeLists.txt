cmake_minimum_required(VERSION 3.8)
project(nbv_planner)

if(NOT CMAKE_CXX_STANDARD)
  set(CMAKE_CXX_STANDARD 17)
  set(CMAKE_CXX_STANDARD_REQUIRED ON)
endif()

if(CMAKE_COMPILER_IS_GNUCXX OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  add_compile_options(-Wall -Wextra -Wpedantic)
endif()

# 1. 查找 ROS 2 依赖包 (支持 ROS 2 Jazzy)
find_package(ament_cmake REQUIRED)
find_package(rclcpp REQUIRED)
find_package(geometry_msgs REQUIRED)
find_package(visualization_msgs REQUIRED)
find_package(octomap_msgs REQUIRED)
find_package(octomap REQUIRED)
find_package(Eigen3 REQUIRED)
find_package(tf2 REQUIRED)
find_package(tf2_ros REQUIRED)
find_package(mavros_msgs REQUIRED)
find_package(ament_cmake_python REQUIRED) 
find_package(tf2_geometry_msgs REQUIRED)

# 2. 指定头文件路径
include_directories(
  include
  include/nbv_planner
  ${OCTOMAP_INCLUDE_DIRS}
  ${EIGEN3_INCLUDE_DIR}
)

# 3. 编译核心算法库
add_library(nbv_core_lib
  src/core/nbv_planner_core.cpp
  src/core/octomap_manager.cpp
  src/core/fov_simulator.cpp
  src/core/information_gain_calculator.cpp
  src/core/energy_model.cpp
  src/core/cost_function.cpp
  src/core/pso_optimizer.cpp  # 新增：PSO 优化器
)
target_link_libraries(nbv_core_lib ${OCTOMAP_LIBRARIES})

# 4. 编译 ROS 2 C++ 节点
add_executable(nbv_planner_node src/nbv_planner_node.cpp)
target_link_libraries(nbv_planner_node nbv_core_lib)
ament_target_dependencies(nbv_planner_node rclcpp geometry_msgs visualization_msgs octomap_msgs tf2 tf2_ros)

add_executable(trajectory_server_node src/trajectory_server_node.cpp)
ament_target_dependencies(trajectory_server_node rclcpp geometry_msgs mavros_msgs tf2 tf2_ros tf2_geometry_msgs)
target_link_libraries(trajectory_server_node Eigen3::Eigen)

# --- 5. 安装 C++ 可执行文件 ---
install(TARGETS
  nbv_planner_node
  trajectory_server_node
  DESTINATION lib/${PROJECT_NAME}
)

# --- 6. 【新增】安装 Python 脚本 ---
install(PROGRAMS
  scripts/bridge_node.py
  scripts/experiment_manager.py
  scripts/pointcloud_evaluator.py
  scripts/data_collector_node.py
  scripts/reconstruction/batch_reconstruction.py
  scripts/reconstruction/colmap_pipeline.py
  scripts/reconstruction/nerf_pipeline.py
  scripts/reconstruction/gs_pipeline.py
  scripts/reconstruction/pointcloud_converter.py
  DESTINATION lib/${PROJECT_NAME}
)

# 7. 安装配置文件
install(DIRECTORY
  config
  DESTINATION share/${PROJECT_NAME}
)

# 8. 安装 launch 文件夹
install(DIRECTORY
  launch
  DESTINATION share/${PROJECT_NAME}
)


install(PROGRAMS
  scripts/experiment_manager.py
  scripts/tf_broadcaster.py
  DESTINATION lib/${PROJECT_NAME}
)

# 9. 打包
ament_package()
