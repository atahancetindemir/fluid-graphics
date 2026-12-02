cmake_minimum_required(VERSION 3.20)
project(fluid-graphics LANGUAGES C CXX)

if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()

set(CMAKE_C_STANDARD 11)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

include(FetchContent)

set(GLFW_BUILD_DOCS     OFF CACHE BOOL "" FORCE)
set(GLFW_BUILD_TESTS    OFF CACHE BOOL "" FORCE)
set(GLFW_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
set(GLFW_BUILD_WAYLAND  OFF CACHE BOOL "" FORCE)
set(GLFW_BUILD_X11      ON  CACHE BOOL "" FORCE)

FetchContent_Declare(
    glfw
    GIT_REPOSITORY https://github.com/glfw/glfw.git
    GIT_TAG        3.4
)

FetchContent_MakeAvailable(glfw)

FetchContent_Declare(
    imgui
    GIT_REPOSITORY https://github.com/ocornut/imgui.git
    GIT_TAG        v1.91.5
)

FetchContent_MakeAvailable(imgui)

set(IMGUI_EXECUTABLES
    ${imgui_SOURCE_DIR}/imgui.cpp
    ${imgui_SOURCE_DIR}/imgui_draw.cpp
    ${imgui_SOURCE_DIR}/imgui_tables.cpp
    ${imgui_SOURCE_DIR}/imgui_widgets.cpp
    ${imgui_SOURCE_DIR}/backends/imgui_impl_glfw.cpp
    ${imgui_SOURCE_DIR}/backends/imgui_impl_opengl3.cpp
)

if(MSVC)
    set(OpenMP_C_FLAGS "/openmp:llvm")
    set(OpenMP_CXX_FLAGS "/openmp:llvm")
endif()
find_package(OpenMP COMPONENTS C CXX)

option(FLUID_DOUBLE "Run the solver in double precision" ON)

add_executable(fluid-graphics
    src/main.cpp
    src/cli.cpp
    src/headless.cpp
    src/simulation.cpp
    src/viewer.cpp
    src/renderer.cpp
    external/glad/src/glad.c
    src/core.c
    src/boundaries.c
    src/scenarios.c
    src/setup.c
    src/preconditioners.c
    ${IMGUI_EXECUTABLES}
)

target_include_directories(fluid-graphics PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/external/glad/include
    ${CMAKE_CURRENT_SOURCE_DIR}/src
    ${imgui_SOURCE_DIR}
    ${imgui_SOURCE_DIR}/backends
)

target_link_libraries(fluid-graphics PRIVATE glfw)
target_compile_definitions(fluid-graphics PRIVATE GLFW_INCLUDE_NONE)
target_compile_definitions(fluid-graphics PRIVATE "FLUID_ASSET_DIR=\"${CMAKE_CURRENT_SOURCE_DIR}/assets\"")
if(FLUID_DOUBLE)
    target_compile_definitions(fluid-graphics PRIVATE FLUID_DOUBLE)
endif()

if(OpenMP_C_FOUND)
    target_link_libraries(fluid-graphics PRIVATE OpenMP::OpenMP_C)
endif()
if(OpenMP_CXX_FOUND)
    target_link_libraries(fluid-graphics PRIVATE OpenMP::OpenMP_CXX)
endif()
