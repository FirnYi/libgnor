find_package(Python3 REQUIRED COMPONENTS Interpreter)
option(GNOR_TEST_SPDK "Run offline SPDK preparation tests (requires local SPDK Git objects)" OFF)

foreach(case IN ITEMS host_queue_split admin_verbs)
    add_test(NAME ${case}
        COMMAND ${CMAKE_COMMAND} -E env "CC=${CMAKE_C_COMPILER}"
            ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/test_host_queue_split.py
            HostQueueSplit.test_${case} -v)
    set_tests_properties(${case} PROPERTIES LABELS "offline" TIMEOUT 90)
endforeach()

add_test(NAME header_boundaries
    COMMAND ${CMAKE_COMMAND} -E env "CC=${CMAKE_C_COMPILER}" "CXX=${CMAKE_CXX_COMPILER}"
        ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/test_headers.py -v)
set_tests_properties(header_boundaries PROPERTIES LABELS "offline" TIMEOUT 90)

if(GNOR_TEST_SPDK)
    find_package(Git REQUIRED)
    file(STRINGS "${PROJECT_SOURCE_DIR}/patches/spdk/BASE" spdk_base LIMIT_COUNT 1)
    execute_process(
        COMMAND ${GIT_EXECUTABLE} -C "${PROJECT_SOURCE_DIR}/spdk"
            cat-file -e "${spdk_base}:lib/nvmf/rdma.c"
        RESULT_VARIABLE spdk_base_missing
        ERROR_QUIET)
    if(NOT spdk_base_missing EQUAL 0)
        message(FATAL_ERROR
            "GNOR_TEST_SPDK requires the pinned SPDK Git objects. "
            "Initialize spdk with git submodule update --init spdk, "
            "or configure with -DGNOR_TEST_SPDK=OFF.")
    endif()
    add_test(NAME prepare_spdk
        COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/test_prepare_spdk.py -v)
    set_tests_properties(prepare_spdk PROPERTIES LABELS "offline;spdk" TIMEOUT 300)
endif()
