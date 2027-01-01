cmake_minimum_required(VERSION 3.24)

if(CMAKE_GENERATOR STREQUAL "NMake Makefiles JOM"
   AND NOT CMAKE_MAKE_PROGRAM
   AND EXISTS "${CMAKE_SOURCE_DIR}/third_party/QtCreator/bin/jom.exe")
    # Qt Creator may select its default JOM generator while running without the
    # Qt Creator bin directory in PATH. Point CMake at the bundled binary.
    set(CMAKE_MAKE_PROGRAM "${CMAKE_SOURCE_DIR}/third_party/QtCreator/bin/jom.exe"
        CACHE FILEPATH "Bundled JOM executable" FORCE)
endif()

if(CMAKE_GENERATOR STREQUAL "NMake Makefiles JOM")
    # Some Qt Creator project profiles retain an x64 platform override from an
    # older Visual Studio generator. NMake/JOM is single-config and rejects it.
    unset(CMAKE_GENERATOR_PLATFORM CACHE)
    unset(CMAKE_GENERATOR_PLATFORM)
endif()

project(AETHER VERSION 0.3.1 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_AUTOMOC ON)

if(MSVC)
    add_compile_options(/utf-8 /W4 /permissive- /EHsc)
    add_compile_definitions(_CRT_SECURE_NO_WARNINGS NOMINMAX WIN32_LEAN_AND_MEAN)
endif()

# Keep the project self-contained when opened directly in Qt Creator.
set(AETHER_BUNDLED_QT "${CMAKE_SOURCE_DIR}/third_party/Qt/6.8.3/msvc2022_64")
set(AETHER_BUNDLED_OPENCV "${CMAKE_SOURCE_DIR}/third_party/opencv/opencv/build")
if(EXISTS "${AETHER_BUNDLED_QT}/lib/cmake/Qt6/Qt6Config.cmake")
    list(APPEND CMAKE_PREFIX_PATH "${AETHER_BUNDLED_QT}")
endif()
if(NOT OpenCV_DIR AND EXISTS "${AETHER_BUNDLED_OPENCV}/OpenCVConfig.cmake")
    set(OpenCV_DIR "${AETHER_BUNDLED_OPENCV}" CACHE PATH "Bundled OpenCV build directory")
endif()

find_package(OpenCV 4.10 REQUIRED)
find_package(Qt6 6.8 REQUIRED COMPONENTS Core Gui Widgets)

message(STATUS "OpenCV_DIR=${OpenCV_DIR}")
message(STATUS "Qt6_DIR=${Qt6_DIR}")

file(GLOB OPENCV_RUNTIME_DLLS "${OpenCV_DIR}/x64/vc16/bin/opencv_world*.dll")

add_custom_target(aether_stage_runtime ALL
    COMMAND ${CMAKE_COMMAND} -E copy_directory
        "${CMAKE_SOURCE_DIR}/assets"
        "${CMAKE_BINARY_DIR}/assets"
    COMMAND ${CMAKE_COMMAND} -E copy_directory
        "${CMAKE_SOURCE_DIR}/assets"
        "${CMAKE_BINARY_DIR}/$<CONFIG>/assets"
    COMMAND ${CMAKE_COMMAND} -E copy_if_different
        ${OPENCV_RUNTIME_DLLS}
        "${CMAKE_BINARY_DIR}"
    COMMAND ${CMAKE_COMMAND} -E copy_if_different
        ${OPENCV_RUNTIME_DLLS}
        "${CMAKE_BINARY_DIR}/$<CONFIG>"
    COMMENT "Staging model assets"
)

function(aether_copy_runtime target_name)
    add_dependencies(${target_name} aether_stage_runtime)
endfunction()

add_library(aether_vision STATIC
    src/app/AsyncImageWriter.cpp
    src/app/AsyncImageWriter.h
    src/app/PerformanceTelemetry.cpp
    src/app/PerformanceTelemetry.h
    src/app/ScreenshotSession.cpp
    src/app/ScreenshotSession.h
    src/gesture/GestureEngine.cpp
    src/gesture/GestureEngine.h
    src/gesture/GestureCalibration.cpp
    src/gesture/GestureCalibration.h
    src/gesture/GestureTypes.h
    src/gesture/HandPosture.cpp
    src/gesture/HandPosture.h
    src/interaction/InteractionController.cpp
    src/interaction/InteractionController.h
    src/particles/Camera3D.cpp
    src/particles/Camera3D.h
    src/particles/D3D11Renderer.cpp
    src/particles/D3D11Renderer.h
    src/particles/LocalGrabField.cpp
    src/particles/LocalGrabField.h
    src/particles/NebulaLook.h
    src/particles/ParticleTypes.h
    src/particles/ParticleWorld.cpp
    src/particles/ParticleWorld.h
    src/particles/SoftwareRenderer.cpp
    src/particles/SoftwareRenderer.h
    src/particles/VisualSettings.h
    src/vision/CameraCapture.cpp
    src/vision/CameraCapture.h
    src/vision/HandPoseEstimator.cpp
    src/vision/HandPoseEstimator.h
    src/vision/LatestFrameGrabber.cpp
    src/vision/LatestFrameGrabber.h
    src/vision/MaskRefiner.cpp
    src/vision/MaskRefiner.h
    src/vision/OverlayRenderer.cpp
    src/vision/OverlayRenderer.h
    src/vision/PalmDetector.cpp
    src/vision/PalmDetector.h
    src/vision/PersonSegmenter.cpp
    src/vision/PersonSegmenter.h
    src/vision/Types.h
    src/vision/VisionEngine.cpp
    src/vision/VisionEngine.h
    src/vision/VideoEnhancer.cpp
    src/vision/VideoEnhancer.h
)
target_include_directories(aether_vision PUBLIC
    "${CMAKE_SOURCE_DIR}/src"
    ${OpenCV_INCLUDE_DIRS}
)
target_link_libraries(aether_vision PUBLIC ${OpenCV_LIBS})
if(WIN32)
    target_link_libraries(aether_vision PUBLIC d3d11 dxgi d3dcompiler)
    target_compile_definitions(aether_vision PRIVATE AETHER_HAS_D3D11=1)
endif()
target_compile_definitions(aether_vision PUBLIC
    AETHER_DEFAULT_ASSETS_DIR="${CMAKE_SOURCE_DIR}/assets"
)

add_executable(aether_probe
    src/probe/main.cpp
)
target_link_libraries(aether_probe PRIVATE aether_vision)
aether_copy_runtime(aether_probe)

add_executable(aether_app WIN32
    src/main.cpp
    src/app/MainWindow.cpp
    src/app/MainWindow.h
    src/app/OperationGuide.cpp
    src/app/OperationGuide.h
    src/app/OnboardingCoach.cpp
    src/app/OnboardingCoach.h
    src/app/ControlPanel.cpp
    src/app/ControlPanel.h
    src/app/CalibrationStore.cpp
    src/app/CalibrationStore.h
    src/app/VisionWorker.cpp
    src/app/VisionWorker.h
)
target_link_libraries(aether_app PRIVATE
    aether_vision
    Qt6::Core
    Qt6::Gui
    Qt6::Widgets
)
aether_copy_runtime(aether_app)

get_target_property(AETHER_QMAKE_EXECUTABLE Qt6::qmake IMPORTED_LOCATION)
get_filename_component(AETHER_QT_BIN_DIR "${AETHER_QMAKE_EXECUTABLE}" DIRECTORY)
find_program(AETHER_WINDEPLOYQT windeployqt HINTS "${AETHER_QT_BIN_DIR}" NO_DEFAULT_PATH)
if(AETHER_WINDEPLOYQT)
    add_custom_command(TARGET aether_app POST_BUILD
        COMMAND "${AETHER_WINDEPLOYQT}" --no-translations
            --no-system-d3d-compiler --no-opengl-sw "$<TARGET_FILE:aether_app>"
        COMMENT "Deploying Qt runtime for aether_app"
    )
endif()

include(CTest)
if(BUILD_TESTING)
    add_executable(aether_model_tests
        tests/model_shape_tests.cpp
    )
    target_link_libraries(aether_model_tests PRIVATE aether_vision)
    aether_copy_runtime(aether_model_tests)
    add_test(NAME aether_model_shapes COMMAND aether_model_tests)

    add_executable(aether_gesture_tests
        tests/gesture_state_tests.cpp
    )
    target_link_libraries(aether_gesture_tests PRIVATE aether_vision)
    add_test(NAME aether_gesture_state COMMAND aether_gesture_tests)

    add_executable(aether_particle_tests
        tests/particle_world_tests.cpp
    )
    target_link_libraries(aether_particle_tests PRIVATE aether_vision)
    add_test(NAME aether_particle_world COMMAND aether_particle_tests)

    add_executable(aether_particle_benchmark
        tests/particle_render_benchmark.cpp
    )
    target_link_libraries(aether_particle_benchmark PRIVATE aether_vision)
    aether_copy_runtime(aether_particle_benchmark)

    add_executable(aether_interaction_tests
        tests/interaction_controller_tests.cpp
    )
    target_link_libraries(aether_interaction_tests PRIVATE aether_vision)
    add_test(NAME aether_interaction COMMAND aether_interaction_tests)

    add_executable(aether_calibration_tests
        tests/gesture_calibration_tests.cpp
    )
    target_link_libraries(aether_calibration_tests PRIVATE aether_vision)
    add_test(NAME aether_gesture_calibration COMMAND aether_calibration_tests)

    add_executable(aether_segmenter_tests
        tests/person_segmenter_tests.cpp
    )
    target_link_libraries(aether_segmenter_tests PRIVATE aether_vision)
    aether_copy_runtime(aether_segmenter_tests)
    add_test(NAME aether_person_segmenter COMMAND aether_segmenter_tests)

    add_executable(aether_renderer_tests
        tests/renderer_feature_tests.cpp
    )
    target_link_libraries(aether_renderer_tests PRIVATE aether_vision)
    add_test(NAME aether_renderer_features COMMAND aether_renderer_tests)

    add_executable(aether_close_range_roi_tests
        tests/extreme_close_roi_tests.cpp
    )
    target_link_libraries(aether_close_range_roi_tests PRIVATE aether_vision)
    add_test(NAME aether_close_range_roi COMMAND aether_close_range_roi_tests)

    add_executable(aether_local_grab_tests
        tests/local_grab_field_tests.cpp
    )
    target_link_libraries(aether_local_grab_tests PRIVATE aether_vision)
    add_test(NAME aether_local_grab_field COMMAND aether_local_grab_tests)

    add_executable(aether_video_enhancement_tests
        tests/video_enhancement_tests.cpp
    )
    target_link_libraries(aether_video_enhancement_tests PRIVATE aether_vision)
    add_test(NAME aether_video_enhancement COMMAND aether_video_enhancement_tests)

    add_executable(aether_calibration_store_tests
        tests/calibration_store_tests.cpp
        src/app/CalibrationStore.cpp
        src/app/CalibrationStore.h
    )
    target_link_libraries(aether_calibration_store_tests PRIVATE aether_vision Qt6::Core)
    add_test(NAME aether_calibration_store COMMAND aether_calibration_store_tests)

    add_executable(aether_overlay_tests
        tests/overlay_renderer_tests.cpp
    )
    target_link_libraries(aether_overlay_tests PRIVATE aether_vision)
    add_test(NAME aether_overlay_renderer COMMAND aether_overlay_tests)

    add_executable(aether_app_runtime_tests
        tests/app_runtime_tests.cpp
    )
    target_link_libraries(aether_app_runtime_tests PRIVATE aether_vision)
    aether_copy_runtime(aether_app_runtime_tests)
    add_test(NAME aether_app_runtime COMMAND aether_app_runtime_tests)

    add_executable(aether_gesture_timing_experiment
        tests/gesture_timing_experiment.cpp
    )
    target_link_libraries(aether_gesture_timing_experiment PRIVATE aether_vision)
    add_test(NAME aether_gesture_timing_experiment COMMAND aether_gesture_timing_experiment)

    add_executable(aether_gesture_particle_tests
        tests/gesture_particle_integration_tests.cpp
    )
    target_link_libraries(aether_gesture_particle_tests PRIVATE aether_vision)
    add_test(NAME aether_gesture_particle_integration COMMAND aether_gesture_particle_tests)

    add_executable(aether_vision_tracking_tests
        tests/vision_tracking_tests.cpp
    )
    target_link_libraries(aether_vision_tracking_tests PRIVATE aether_vision)
    aether_copy_runtime(aether_vision_tracking_tests)
    add_test(NAME aether_vision_tracking COMMAND aether_vision_tracking_tests)

    add_executable(aether_vision_tracking_benchmark
        tests/vision_tracking_benchmark.cpp
    )
    target_link_libraries(aether_vision_tracking_benchmark PRIVATE aether_vision)
    aether_copy_runtime(aether_vision_tracking_benchmark)

    add_executable(aether_video_enhancement_benchmark
        tests/video_enhancement_benchmark.cpp
    )
    target_link_libraries(aether_video_enhancement_benchmark PRIVATE aether_vision)

    add_executable(aether_gpu_renderer_benchmark
        tests/gpu_renderer_benchmark.cpp
    )
    target_link_libraries(aether_gpu_renderer_benchmark PRIVATE aether_vision)

    add_executable(aether_d3d11_backend_tests
        tests/gpu_renderer_tests.cpp
    )
    target_link_libraries(aether_d3d11_backend_tests PRIVATE aether_vision)
    add_test(NAME aether_d3d11_backend COMMAND aether_d3d11_backend_tests)

    add_executable(aether_visual_settings_tests
        tests/visual_settings_tests.cpp
        src/app/MainWindow.cpp
        src/app/MainWindow.h
        src/app/OperationGuide.cpp
        src/app/OperationGuide.h
        src/app/OnboardingCoach.cpp
        src/app/OnboardingCoach.h
        src/app/ControlPanel.cpp
        src/app/ControlPanel.h
        src/app/CalibrationStore.cpp
        src/app/CalibrationStore.h
        src/app/VisionWorker.cpp
        src/app/VisionWorker.h
    )
    target_link_libraries(aether_visual_settings_tests PRIVATE
        aether_vision
        Qt6::Core
        Qt6::Gui
        Qt6::Widgets
    )
    aether_copy_runtime(aether_visual_settings_tests)
    add_test(NAME aether_visual_settings COMMAND aether_visual_settings_tests)

    add_executable(aether_operation_guide_tests
        tests/operation_guide_tests.cpp
        src/app/OperationGuide.cpp
        src/app/OperationGuide.h
    )
    target_link_libraries(aether_operation_guide_tests PRIVATE aether_vision Qt6::Core)
    add_test(NAME aether_operation_guide COMMAND aether_operation_guide_tests)

    add_executable(aether_onboarding_tests
        tests/onboarding_tests.cpp
        src/app/OnboardingCoach.cpp
        src/app/OnboardingCoach.h
    )
    target_link_libraries(aether_onboarding_tests PRIVATE aether_vision)
    add_test(NAME aether_onboarding COMMAND aether_onboarding_tests)

    add_executable(aether_visual_preset_tests
        tests/visual_preset_tests.cpp
        src/particles/VisualPresets.h
    )
    target_link_libraries(aether_visual_preset_tests PRIVATE aether_vision)
    add_test(NAME aether_visual_presets COMMAND aether_visual_preset_tests)

    add_executable(aether_fling_rate_replay_tests
        tests/fling_rate_replay_tests.cpp
    )
    target_link_libraries(aether_fling_rate_replay_tests PRIVATE aether_vision)
    add_test(NAME aether_fling_rate_replay COMMAND aether_fling_rate_replay_tests)

    add_executable(aether_sky_depth_tests
        tests/sky_depth_tests.cpp
    )
    target_link_libraries(aether_sky_depth_tests PRIVATE aether_vision)
    add_test(NAME aether_sky_depth COMMAND aether_sky_depth_tests)
endif()

# Qt Creator's default NMake/JOM generator on localized MSVC installations can
# finish with empty compiler .d files, so editing a shared header may rebuild
# only some translation units. For ABI-bearing structs that produces mixed old/
# new layouts and crashes on the first non-empty event vector. Makefile object
# dependencies do not depend on parsing localized /showIncludes output.
if(CMAKE_GENERATOR STREQUAL "NMake Makefiles JOM")
    file(GLOB_RECURSE AETHER_HEADER_DEPENDENCIES CONFIGURE_DEPENDS
        "${CMAKE_SOURCE_DIR}/src/*.h"
        "${CMAKE_SOURCE_DIR}/src/*.inc"
    )
    foreach(aether_target IN ITEMS aether_vision aether_probe aether_app
            aether_model_tests aether_gesture_tests aether_particle_tests
            aether_particle_benchmark aether_interaction_tests
            aether_calibration_tests aether_segmenter_tests
            aether_renderer_tests aether_calibration_store_tests
            aether_overlay_tests aether_app_runtime_tests
            aether_gesture_timing_experiment aether_gesture_particle_tests
            aether_vision_tracking_tests aether_operation_guide_tests
            aether_visual_settings_tests
            aether_fling_rate_replay_tests aether_local_grab_tests
            aether_video_enhancement_tests aether_d3d11_backend_tests
            aether_video_enhancement_benchmark aether_gpu_renderer_benchmark
            aether_sky_depth_tests)
        if(NOT TARGET ${aether_target})
            continue()
        endif()
        get_target_property(aether_target_sources ${aether_target} SOURCES)
        foreach(aether_source IN LISTS aether_target_sources)
            if(aether_source MATCHES "\\.(cpp|cc|cxx)$")
                set_property(SOURCE "${aether_source}" APPEND PROPERTY
                    OBJECT_DEPENDS "${AETHER_HEADER_DEPENDENCIES}")
            endif()
        endforeach()
    endforeach()
endif()
