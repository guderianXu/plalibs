cmake_minimum_required(VERSION 3.25)
project(plasfm_consumer LANGUAGES CXX)

find_package(plasfm CONFIG REQUIRED)

add_executable(plasfm_consumer main.cpp)
target_compile_features(plasfm_consumer PRIVATE cxx_std_20)
target_link_libraries(plasfm_consumer PRIVATE plasfm::plasfm)
if(TARGET plasfm::photos)
    target_link_libraries(plasfm_consumer PRIVATE plasfm::photos)
    target_compile_definitions(plasfm_consumer PRIVATE TEST_PLASFM_PHOTOS)
endif()

include(CTest)
if(BUILD_TESTING)
    add_test(NAME plasfm_installed_consumer COMMAND plasfm_consumer)
endif()
