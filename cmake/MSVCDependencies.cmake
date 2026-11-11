# Ninja matches /showIncludes output as bytes. CMake's MSVC detection uses
# ENCODING AUTO, which can transcode that output using the ANSI code page when
# the configure process has no console. Keep the compiler's actual bytes so a
# localized compiler does not silently produce an empty header dependency set.
function(placvConfigureMsvcDependencies)
    if(NOT MSVC OR NOT CMAKE_GENERATOR MATCHES "^Ninja")
        return()
    endif()

    set(probe_dir "${CMAKE_CURRENT_BINARY_DIR}/CMakeFiles/placv-showincludes")
    file(MAKE_DIRECTORY "${probe_dir}")
    file(WRITE "${probe_dir}/placv_dependency_probe.h" "#pragma once\n")
    file(WRITE "${probe_dir}/probe.cpp" "#include \"placv_dependency_probe.h\"\nint main() { return 0; }\n")
    separate_arguments(compiler_arguments NATIVE_COMMAND "${CMAKE_CXX_COMPILER_ARG1}")
    execute_process(
        COMMAND "${CMAKE_CXX_COMPILER}" ${compiler_arguments}
            /nologo /showIncludes /Zs /TP "${probe_dir}/probe.cpp"
        WORKING_DIRECTORY "${probe_dir}"
        RESULT_VARIABLE probe_result
        OUTPUT_VARIABLE probe_output
        ERROR_VARIABLE probe_error
        ENCODING NONE
        TIMEOUT 20)
    if(NOT probe_result STREQUAL "0")
        message(FATAL_ERROR
            "PlaCV could not detect the MSVC header dependency prefix (${probe_result}).\n"
            "${probe_output}\n${probe_error}")
    endif()

    # Only the line naming our header is relevant. Locate the absolute Windows
    # path (drive letter or UNC) without assuming any particular diagnostic language.
    string(REGEX MATCH "(^|\n)[^\r\n]*[/\\\\]placv_dependency_probe[.]h(\r?\n|$)"
        include_line "${probe_output}")
    string(REGEX REPLACE "^[\r\n]+|[\r\n]+$" "" include_line "${include_line}")
    string(REGEX MATCH "[A-Za-z]:[/\\\\]|\\\\\\\\" path_start "${include_line}")
    if(include_line STREQUAL "" OR path_start STREQUAL "")
        message(FATAL_ERROR
            "PlaCV could not identify the MSVC /showIncludes header path.\n"
            "${probe_output}\n${probe_error}")
    endif()
    string(FIND "${include_line}" "${path_start}" prefix_length)
    if(prefix_length LESS 1)
        message(FATAL_ERROR "PlaCV detected an empty MSVC /showIncludes prefix: ${include_line}")
    endif()
    string(SUBSTRING "${include_line}" 0 ${prefix_length} include_prefix)
    set(CMAKE_CXX_CL_SHOWINCLUDES_PREFIX "${include_prefix}" PARENT_SCOPE)
    set(CMAKE_CL_SHOWINCLUDES_PREFIX "${include_prefix}" PARENT_SCOPE)
endfunction()
