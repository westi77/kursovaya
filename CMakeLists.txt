cmake_minimum_required(VERSION 3.16)
project(texture_segmentation LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
find_package(OpenCV REQUIRED)

#исходники
add_executable(texture_segmentation
    src/main.cpp
    src/common.cpp
    src/texture_features.cpp
    src/segmentation.cpp
  src/metrics.cpp)

#заголовки и OpenCV
target_include_directories(texture_segmentation PRIVATE src ${OpenCV_INCLUDE_DIRS})
target_link_libraries(texture_segmentation PRIVATE ${OpenCV_LIBS})
#оптимизация и предупреждения
target_compile_options(texture_segmentation PRIVATE -O2 -Wall)
