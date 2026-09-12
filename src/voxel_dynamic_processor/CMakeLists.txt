cmake_minimum_required(VERSION 3.0.2)
project(voxel_dynamic_processor)

set(CMAKE_CXX_STANDARD 14)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -std=c++14 -O3")

find_package(catkin REQUIRED)
find_package(Eigen3 REQUIRED)

catkin_package(
  INCLUDE_DIRS include
  LIBRARIES voxel_dynamic_processor
  DEPENDS EIGEN3
)

include_directories(
  include
  ${catkin_INCLUDE_DIRS}
  ${EIGEN3_INCLUDE_DIR}
)


add_library(voxel_dynamic_processor
  src/temporal_residual_test.cpp
  src/spatial_probability_regularization.cpp
  src/bayes_temporal_smoother.cpp
)

target_link_libraries(voxel_dynamic_processor
  ${catkin_LIBRARIES}
)

add_dependencies(voxel_dynamic_processor
  ${${PROJECT_NAME}_EXPORTED_TARGETS}
  ${catkin_EXPORTED_TARGETS}
)
