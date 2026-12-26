# nr_cell: the ESP32-S3 as a small 5G test cell (gNB), band n1, 10 MHz (main/app_main.c). NR_CELL_LAB=1 in the
# environment adds sdkconfig.lab (the radio may transmit: the cabled, shielded lab only).
cmake_minimum_required(VERSION 3.22)

# Everything is vendored: no component manager, no network at configure time.
set(ENV{IDF_COMPONENT_MANAGER} 0)
set(EXTRA_COMPONENT_DIRS "${CMAKE_CURRENT_LIST_DIR}/../../components/common" "${CMAKE_CURRENT_LIST_DIR}/../../components/tower")
set(SDKCONFIG_DEFAULTS "${CMAKE_CURRENT_LIST_DIR}/../../components/modem/lte_netif/sdkconfig.lte"
                       "${CMAKE_CURRENT_LIST_DIR}/sdkconfig.defaults")
if("$ENV{NR_CELL_LAB}" STREQUAL "1")
  list(APPEND SDKCONFIG_DEFAULTS "${CMAKE_CURRENT_LIST_DIR}/sdkconfig.lab")
endif()
if("$ENV{NR_CELL_CALLS}" STREQUAL "1")
  list(APPEND SDKCONFIG_DEFAULTS "${CMAKE_CURRENT_LIST_DIR}/sdkconfig.calls")
endif()

include($ENV{IDF_PATH}/tools/cmake/project.cmake)
# Only main and what it REQUIRES (plus IDF's common components).
idf_build_set_property(MINIMAL_BUILD ON)
# No home paths in the image or its debug info.
get_filename_component(repo "${CMAKE_CURRENT_LIST_DIR}/../.." ABSOLUTE)
foreach(map "$ENV{HOME}=~" "$ENV{IDF_PATH}=/IDF" "${repo}=.") # the last match wins
  if(NOT map MATCHES "^=")
    idf_build_set_property(COMPILE_OPTIONS "-ffile-prefix-map=${map}" APPEND)
  endif()
endforeach()
# The lab build can pass the phones' packets to a PC program and back (components/tower/core/tower_host.h).
if("$ENV{NR_CELL_LAB}" STREQUAL "1")
  idf_build_set_property(COMPILE_DEFINITIONS "TOWER_HOST=1" APPEND)
  idf_build_set_property(COMPILE_OPTIONS "-US3_LTE_RLC_SDU_BYTES;-DS3_LTE_RLC_SDU_BYTES=876" APPEND)	# tower_attach.h asks for it
endif()
# The radio loop writes the log itself: a full port may hold it for 2 ms, not for 500.
idf_build_set_property(COMPILE_DEFINITIONS "SDR_CONSOLE_GONE_US=2000" APPEND)
project(nr_cell)
