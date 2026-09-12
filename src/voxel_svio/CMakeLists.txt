cmake_minimum_required(VERSION 3.0.2)
project(voxel_svio)

set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -std=c++14 -O3")

find_package(catkin REQUIRED COMPONENTS
  eigen_conversions
  geometry_msgs
  nav_msgs
  pcl_conversions
  pcl_ros
  message_filters
  roscpp
  rospy
  sensor_msgs
  image_transport
  std_msgs
  tf
  cv_bridge
  voxel_dynamic_processor
)

include(FetchContent)

FetchContent_Declare(
        tessil 
	SOURCE_DIR ${PROJECT_SOURCE_DIR}/thirdLibrary/tessil-src)

if (NOT tessil_POPULATED)
    set(BUILD_TESTING OFF)
    FetchContent_Populate(tessil)

    add_library(robin_map INTERFACE)
    add_library(tsl::robin_map ALIAS robin_map)

    target_include_directories(robin_map INTERFACE
            "$<BUILD_INTERFACE:${tessil_SOURCE_DIR}/include>")

    list(APPEND headers "${tessil_SOURCE_DIR}/include/tsl/robin_growth_policy.h"
            "${tessil_SOURCE_DIR}/include/tsl/robin_hash.h"
            "${tessil_SOURCE_DIR}/include/tsl/robin_map.h"
            "${tessil_SOURCE_DIR}/include/tsl/robin_set.h")
    target_sources(robin_map INTERFACE "$<BUILD_INTERFACE:${headers}>")

    if (MSVC)
        target_sources(robin_map INTERFACE
                "$<BUILD_INTERFACE:${tessil_SOURCE_DIR}/tsl-robin-map.natvis>")
    endif ()
endif ()

find_package(Eigen3 REQUIRED)
find_package(Ceres REQUIRED)
find_package(OpenCV REQUIRED)
find_package(PCL REQUIRED)

catkin_package(
  CATKIN_DEPENDS geometry_msgs nav_msgs roscpp rospy std_msgs voxel_dynamic_processor
  DEPENDS EIGEN3 PCL
  INCLUDE_DIRS
)

include_directories(
  ${catkin_INCLUDE_DIRS}
  ${EIGEN3_INCLUDE_DIR}
  ${CERES_INCLUDE_DIRS}
  ${OpenCV_INCLUDE_DIRS}
  ${PCL_INCLUDE_DIRS}
  src
  src/backend
  src/common
  src/frontend
  src/initialization
  src/mapping
)

add_executable(
  vio_node
  src/stereoVio.cpp
  src/voxel_aux_state_updater.cpp
  src/backend/msckf.cpp
  src/backend/preIntegration.cpp
  src/backend/state.cpp
  src/backend/stateHelper.cpp
  src/backend/updaterHelper.cpp
  src/common/camera.cpp
  src/common/parameters.cpp
  src/common/quatOps.cpp
  src/common/sensorData.cpp
  src/common/utility.cpp
  src/frontend/feature.cpp
  src/frontend/featureHelper.cpp
  src/frontend/featureTracker.cpp
  src/frontend/frame.cpp
  src/frontend/pixelSelector.cpp
  src/initialization/initializer.cpp
  src/initialization/initializerHelper.cpp
  src/mapping/mapManagement.cpp
  src/mapping/mapPoint.cpp
)
target_link_libraries(vio_node ${catkin_LIBRARIES} ${CERES_LIBRARIES} ${OpenCV_LIBRARIES} ${PCL_LIBRARIES} robin_map ${voxel_dynamic_processor_LIBRARIES})
