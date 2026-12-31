# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

set(live_backend "${FLAGCV_BENCHMARK_IMGPROC_BACKEND}")
if(NOT TARGET flagcv_${live_backend} OR NOT BUILD_SHARED_LIBS)
  message(FATAL_ERROR "Live Imgproc benchmarks require the selected backend and shared FlagCV")
endif()
if(live_backend STREQUAL "nvidia")
  find_package(OpenCV 5 REQUIRED COMPONENTS core imgproc cudawarping cudaimgproc cudaarithm cudafilters)
  find_package(CUDAToolkit REQUIRED)
  set(live_libraries opencv_cudawarping opencv_cudaimgproc opencv_cudaarithm opencv_cudafilters CUDA::cudart)
elseif(live_backend STREQUAL "amd" OR live_backend STREQUAL "hygon")
  find_package(OpenCV 5 REQUIRED COMPONENTS core imgproc)
  find_package(hip REQUIRED)
  set(live_libraries hip::host)
else()
  message(FATAL_ERROR "Unsupported Imgproc live backend: ${live_backend}")
endif()

find_package(Python3 REQUIRED COMPONENTS Interpreter)
set(imgproc_manifest "${PROJECT_SOURCE_DIR}/workloads/imgproc.json")
set(imgproc_generator "${PROJECT_SOURCE_DIR}/workloads/generate_imgproc_cases.py")
foreach(family IN ITEMS first geometry batch)
  list(APPEND imgproc_fixtures "${CMAKE_CURRENT_BINARY_DIR}/${family}_cases.inc")
endforeach()
add_custom_command(OUTPUT ${imgproc_fixtures}
  COMMAND Python3::Interpreter "${imgproc_generator}" "${imgproc_manifest}"
          "${CMAKE_CURRENT_BINARY_DIR}"
  DEPENDS "${imgproc_generator}" "${imgproc_manifest}"
  VERBATIM)
add_custom_target(flagcv_imgproc_workloads DEPENDS ${imgproc_fixtures})

set(runners "${CMAKE_INSTALL_LIBEXECDIR}/flagcv")
file(RELATIVE_PATH runtime_from_runner "${CMAKE_INSTALL_FULL_LIBEXECDIR}/flagcv"
     "${CMAKE_INSTALL_FULL_LIBDIR}")
add_custom_target(flagcv_imgproc_live DEPENDS flagcv_${live_backend})
foreach(name IN ITEMS first geometry arithmetic_filters batch)
  add_executable(flagcv_imgproc_${name} ${name}.cpp)
  target_compile_features(flagcv_imgproc_${name} PRIVATE cxx_std_17)
  add_dependencies(flagcv_imgproc_${name} flagcv_imgproc_workloads)
  target_include_directories(flagcv_imgproc_${name} PRIVATE "${CMAKE_CURRENT_BINARY_DIR}"
                             "${PROJECT_SOURCE_DIR}/tests/cpp/common"
                             "${FLAGCV_VALIDATION_HEADERS}")
  target_link_libraries(flagcv_imgproc_${name} PRIVATE flagcv opencv_core opencv_imgproc
                        ${live_libraries})
  target_compile_definitions(flagcv_imgproc_${name} PRIVATE FLAGCV_LIVE_BACKEND="${live_backend}")
  if(NOT live_backend STREQUAL "nvidia")
    target_compile_definitions(flagcv_imgproc_${name} PRIVATE
                               FLAGCV_TEST_HIP=1 FLAGCV_TEST_VENDOR="${live_backend}")
  endif()
  set_target_properties(flagcv_imgproc_${name} PROPERTIES INSTALL_RPATH "$ORIGIN/${runtime_from_runner}")
  add_dependencies(flagcv_imgproc_live flagcv_imgproc_${name})
  install(TARGETS flagcv_imgproc_${name} RUNTIME DESTINATION "${runners}")
endforeach()

foreach(name IN ITEMS first spatial)
  add_library(flagcv_imgproc_${name}_bridge SHARED ${name}_bridge.cpp)
  target_compile_features(flagcv_imgproc_${name}_bridge PRIVATE cxx_std_17)
  target_include_directories(flagcv_imgproc_${name}_bridge PRIVATE "${PROJECT_SOURCE_DIR}")
  target_link_libraries(flagcv_imgproc_${name}_bridge PRIVATE flagcv ${CMAKE_DL_LIBS})
  target_compile_definitions(flagcv_imgproc_${name}_bridge PRIVATE FLAGCV_LIVE_BACKEND="${live_backend}")
  set_target_properties(flagcv_imgproc_${name}_bridge PROPERTIES INSTALL_RPATH "$ORIGIN/${runtime_from_runner}")
  add_dependencies(flagcv_imgproc_live flagcv_imgproc_${name}_bridge)
  install(TARGETS flagcv_imgproc_${name}_bridge LIBRARY DESTINATION "${runners}")
endforeach()

set(FLAGCV_BENCHMARK_SOURCE_ID "" CACHE STRING "Source Git commit or tree ID for packaged Imgproc runners")
set(revision "${FLAGCV_BENCHMARK_SOURCE_ID}")
if(NOT revision)
  execute_process(COMMAND git rev-parse HEAD WORKING_DIRECTORY "${PROJECT_SOURCE_DIR}"
                  OUTPUT_VARIABLE revision OUTPUT_STRIP_TRAILING_WHITESPACE)
endif()
string(LENGTH "${revision}" revision_length)
if(NOT revision_length EQUAL 40 OR NOT revision MATCHES "^[0-9a-f]+$")
  message(FATAL_ERROR "Set FLAGCV_BENCHMARK_SOURCE_ID to the source Git commit or tree ID")
endif()
file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/live-install.json"
  "{\"revision\":\"${revision}\",\"runners\":\"${runners}\",\"backend\":\"${live_backend}\",\"libdir\":\"${CMAKE_INSTALL_LIBDIR}\"}\n")
install(FILES first.py geometry.py arithmetic_filters.py batch.py live_support.py u8_k13_reference.py
              "${CMAKE_CURRENT_BINARY_DIR}/live-install.json"
        DESTINATION "${CMAKE_INSTALL_DATADIR}/flagcv/benchmark/imgproc")
install(FILES "${imgproc_manifest}" RENAME cases.json
        DESTINATION "${CMAKE_INSTALL_DATADIR}/flagcv/benchmark/imgproc")
# Preserve the import paths used by the source checkout in the relocated package.
foreach(file IN ITEMS
    benchmark/__init__.py benchmark/protocol.py benchmark/imgproc_live.py
    reference/tolerance.json
    tests/__init__.py tests/python/__init__.py tests/python/common/__init__.py
    tests/python/common/projective.py tests/python/common/border_threshold.py
    tests/python/common/tolerance.py
    workloads/__init__.py workloads/imgproc.py workloads/projective.py)
  get_filename_component(directory "${file}" DIRECTORY)
  install(FILES "${PROJECT_SOURCE_DIR}/${file}"
          DESTINATION "${CMAKE_INSTALL_DATADIR}/flagcv/${directory}")
endforeach()
